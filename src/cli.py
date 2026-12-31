"""Command-line interface, built with Python Fire."""
import sys
from collections.abc import Callable

from src import pipeline
from src.evaluate import recall_at_k
from src.indexer import build_index, load_index
from src.models import RagDataset, StudentSearchResults


MAX_CHUNK_SIZE = 2000
RAW_DIR = "data/raw"
INDEX_DIR = "data/processed"


def check_k(k: object) -> int:
    """Make sure k is a positive integer."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer (got {k!r})")
    return k


def check_query(query: object) -> str:
    """Make sure the query is a non empty text."""
    text = str(query).strip()
    if not text:
        raise ValueError("the query is empty")
    return text


def run_safely(command: Callable[[], None]) -> None:
    """Run a command and print a clean message instead of a traceback."""
    try:
        command()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


class RagCLI:
    """RAG against the machine: ask questions about the vLLM codebase."""

    def index(self, max_chunk_size: int = 2000, raw_dir: str = RAW_DIR,
              index_dir: str = INDEX_DIR) -> None:
        """Index the corpus."""
        def command() -> None:
            size = check_k(max_chunk_size)
            if size > MAX_CHUNK_SIZE:
                raise ValueError(
                    f"max_chunk_size must be <= {MAX_CHUNK_SIZE}"
                )
            count = build_index(raw_dir, index_dir, size)
            print(f"Indexed {count} chunks into {index_dir}/")
        run_safely(command)

    def search(self, query: str = "", k: int = 10,
               index_dir: str = INDEX_DIR) -> None:
        """Search the sources of one query."""
        def command() -> None:
            text = check_query(query)
            top_k = check_k(k)
            refs, bm25 = load_index(index_dir)
            for i, score in pipeline.rank(refs, bm25, text, top_k):
                path, start, end = refs[i]
                print(f"{score:6.1f}  {path} [{start}:{end}]")
        run_safely(command)

    def search_dataset(self, dataset_path: str = "", k: int = 10,
                       save_directory: str = "data/output/search_results",
                       index_dir: str = INDEX_DIR) -> None:
        """Search every question of a dataset."""
        def command() -> None:
            if not dataset_path:
                raise ValueError("--dataset_path is required")
            top_k = check_k(k)
            path = pipeline.search_dataset(dataset_path, top_k,
                                           save_directory, index_dir)
            print(f"Saved student_search_results to {path}")
        run_safely(command)

    def evaluate(self, student_search_results_path: str = "",
                 dataset_path: str = "") -> None:
        """Print the recall@k of a search results file."""
        def command() -> None:
            if not student_search_results_path or not dataset_path:
                raise ValueError("--student_search_results_path and "
                                 "--dataset_path are required")
            results = pipeline.load_json_model(student_search_results_path,
                                               StudentSearchResults)
            dataset = pipeline.load_json_model(dataset_path, RagDataset)
            ks = [k for k in (1, 3, 5, 10) if k <= results.k]
            for k, value in recall_at_k(results, dataset, ks).items():
                print(f"Recall@{k}: {value:.3f}")
        run_safely(command)

    def answer(self, query: str = "", k: int = 5,
               index_dir: str = INDEX_DIR) -> None:
        """Answer one question and show the sources."""
        def command() -> None:
            text = check_query(query)
            top_k = check_k(k)
            refs, bm25 = load_index(index_dir)
            sources = pipeline.search(refs, bm25, text, top_k)
            if not sources:
                raise ValueError("no source found for this query")
            print(pipeline.cached_answer(text, sources, index_dir))
            print("\nSources:")
            for source in sources:
                print(f"- {source.file_path} "
                      f"[{source.first_character_index}:"
                      f"{source.last_character_index}]")
        run_safely(command)

    def answer_dataset(self, student_search_results_path: str = "",
                       save_directory: str =
                       "data/output/search_results_and_answer") -> None:
        """Answer every question of a search results file."""
        def command() -> None:
            if not student_search_results_path:
                raise ValueError("--student_search_results_path is required")
            path = pipeline.answer_dataset(student_search_results_path,
                                           save_directory)
            print(f"Saved student_search_results_and_answer to {path}")
        run_safely(command)

    def serve(self, port: int = 8000, index_dir: str = INDEX_DIR) -> None:
        """Start the local HTTP API."""
        def command() -> None:
            import uvicorn

            from src.api import create_app

            uvicorn.run(create_app(index_dir), host="127.0.0.1", port=port)
        run_safely(command)
