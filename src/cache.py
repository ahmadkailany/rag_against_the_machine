"""Cache: remember the answers we already wrote."""
import hashlib
import json
from pathlib import Path

from src.generator import MODEL_NAME, SYSTEM_PROMPT

CACHE_FILE = "cache.json"


def make_key(question: str, texts: list[str]) -> str:
    """Return a short key made from everything the model reads."""
    content = json.dumps([MODEL_NAME, SYSTEM_PROMPT, question, texts])
    return hashlib.sha256(content.encode()).hexdigest()


def load_cache(directory: str) -> dict[str, str]:
    """Read the saved answers (empty if missing or damaged)."""
    try:
        with open(Path(directory) / CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cache(directory: str, cache: dict[str, str]) -> None:
    """Write all the answers to the cache file."""
    with open(Path(directory) / CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
