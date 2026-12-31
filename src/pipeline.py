"""Pipeline: search one question or a whole dataset."""
import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from src.bm25 import BM25
from src.cache import load_cache, make_key, save_cache
from src.generator import Generator
from src.indexer import load_index, read_text
from src.models import (MinimalAnswer, MinimalSearchResults, MinimalSource,
                        RagDataset, StudentSearchResults,
                        StudentSearchResultsAndAnswer)
from src.tokenizer import tokenize

T = TypeVar("T", bound=BaseModel)
LOW_PRIORITY_DIRS = {"tests", "benchmarks", "examples"}
LOW_PRIORITY_WEIGHT = 0.7
MAX_OVERLAP = 0.5
MAX_SOURCES = 5


def load_json_model(path: str, model: type[T]) -> T:
    """Read a JSON file and validate it with a pydantic model."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            return model.model_validate(json.load(f))
    except json.JSONDecodeError as e:
        raise ValueError(f"malformed JSON in {path}: {e}") from e
    except ValidationError as e:
        raise ValueError(f"{path} is not a valid {model.__name__}") from e


def save_json_model(data: BaseModel, directory: str, name: str) -> Path:
    """Write a pydantic model as JSON in directory/name."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    with open(path, "w", encoding="utf-8") as f:
        f.write(data.model_dump_json(indent=2))
    return path


def path_weight(path: str) -> float:
    """Score multiplier of a file, depending on its folders."""
    folders = set(path.split("/")[:-1])
    return LOW_PRIORITY_WEIGHT if folders & LOW_PRIORITY_DIRS else 1.0


def overlap_ratio(a: tuple[str, int, int], b: tuple[str, int, int]) -> float:
    """How much of chunk a is inside chunk b (0.0 to 1.0)."""
    if a[0] != b[0]:
        return 0.0
    common = min(a[2], b[2]) - max(a[1], b[1])
    return max(common, 0) / (a[2] - a[1])


def remove_duplicates(refs: list[tuple[str, int, int]],
                      results: list[tuple[int, float]],
                      k: int) -> list[tuple[int, float]]:
    """Keep the k best chunks, skipping text we already have."""
    kept: list[tuple[int, float]] = []
    for i, score in results:
        if len(kept) == k:
            break
        if all(overlap_ratio(refs[i], refs[j]) <= MAX_OVERLAP
               for j, _ in kept):
            kept.append((i, score))
    return kept


def rank(refs: list[tuple[str, int, int]], bm25: BM25, query: str,
         k: int) -> list[tuple[int, float]]:
    """Return (chunk number, weighted score) of the k best chunks."""
    scores = bm25.score(tokenize(query))
    results = [(i, score * path_weight(refs[i][0]))
               for i, score in enumerate(scores) if score > 0]
    results.sort(key=lambda result: result[1], reverse=True)
    return remove_duplicates(refs, results, k)


def search(refs: list[tuple[str, int, int]], bm25: BM25, query: str,
           k: int) -> list[MinimalSource]:
    """Return the k best sources of a query."""
    sources: list[MinimalSource] = []
    for i, _ in rank(refs, bm25, query, k):
        path, start, end = refs[i]
        sources.append(MinimalSource(file_path=path,
                                     first_character_index=start,
                                     last_character_index=end))
    return sources


def search_dataset(dataset_path: str, k: int, save_directory: str,
                   index_dir: str) -> Path:
    """Search every question of a dataset and save the results."""
    dataset = load_json_model(dataset_path, RagDataset)
    refs, bm25 = load_index(index_dir)
    results: list[MinimalSearchResults] = []
    for q in tqdm(dataset.rag_questions, desc="Searching", unit="question"):
        results.append(MinimalSearchResults(
            question_id=q.question_id, question=q.question,
            retrieved_sources=search(refs, bm25, q.question, k)))
    output = StudentSearchResults(search_results=results, k=k)
    return save_json_model(output, save_directory, Path(dataset_path).name)


def read_source(source: MinimalSource) -> str:
    """Return the text of a source."""
    text = read_text(source.file_path)
    return text[source.first_character_index:source.last_character_index]


def answer(generator: Generator, question: str,
           sources: list[MinimalSource]) -> str:
    """Answer a question with the text of its sources."""
    texts = [read_source(source) for source in sources[:MAX_SOURCES]]
    return generator.answer(question, texts)


def cached_answer(question: str, sources: list[MinimalSource],
                  directory: str) -> str:
    """Answer a question, or reuse the answer we saved before."""
    texts = [read_source(source) for source in sources[:MAX_SOURCES]]
    key = make_key(question, texts)
    cache = load_cache(directory)
    if key not in cache:
        cache[key] = Generator().answer(question, texts)
        save_cache(directory, cache)
    return cache[key]


def answer_dataset(results_path: str, save_directory: str) -> Path:
    """Answer every question of a search results file."""
    data = load_json_model(results_path, StudentSearchResults)
    generator = Generator()
    answers: list[MinimalAnswer] = []
    for result in tqdm(data.search_results, desc="Answering",
                       unit="question"):
        text = answer(generator, result.question, result.retrieved_sources)
        answers.append(MinimalAnswer(**result.model_dump(), answer=text))
    output = StudentSearchResultsAndAnswer(search_results=answers, k=data.k)
    return save_json_model(output, save_directory, Path(results_path).name)
