"""Indexing: read the corpus and cut every file into chunks."""
import pickle
from pathlib import Path

from tqdm import tqdm

from src.bm25 import BM25
from src.chunking import chunk_file
from src.tokenizer import tokenize

EXTENSIONS = {".py", ".md", ".rst", ".txt"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv"}
MAX_FILE_SIZE = 2_000_000
INDEX_FILE = "index.pkl"


def list_files(raw_dir: str) -> list[str]:
    """Return every file to index, as paths like data/raw/..."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {raw_dir}")
    files: list[str] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        if path.stat().st_size > MAX_FILE_SIZE:
            continue
        files.append(path.as_posix())
    return sorted(files)


def read_text(path: str) -> str:
    """Read a text file (badbytes are replaced , never crash)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def collect_chunks(
    paths: list[str], max_size: int
) -> tuple[list[tuple[str, int, int]], list[list[str]]]:
    """Chunk every file; return the chunk references and their words."""
    refs: list[tuple[str, int, int]] = []
    docs: list[list[str]] = []
    for path in tqdm(paths, desc="Chunking files", unit="file"):
        try:
            text = read_text(path)
        except OSError as e:
            tqdm.write(f"Skipped {path}: {e}")
            continue
        path_words = tokenize(path)
        for start, end in chunk_file(path, text, max_size):
            refs.append((path, start, end))
            docs.append(path_words + tokenize(text[start:end]))
    return refs, docs


def build_index(raw_dir: str, index_dir: str, max_chunk_size: int) -> int:
    """Build the index of every file in raw_dir and save it."""
    refs, docs = collect_chunks(list_files(raw_dir), max_chunk_size)
    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / INDEX_FILE, "wb") as f:
        pickle.dump((refs, BM25(docs)), f)
    return len(refs)


def load_index(index_dir: str) -> tuple[list[tuple[str, int, int]], BM25]:
    """Load the saved index (clear error if it does not exist)."""
    path = Path(index_dir) / INDEX_FILE
    if not path.is_file():
        raise FileNotFoundError("no index found, run the index command first")
    with open(path, "rb") as f:
        refs, bm25 = pickle.load(f)
    return refs, bm25
