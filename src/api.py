"""Local HTTP API: search and answer from a browser."""
from typing import Any
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from src import pipeline
from src.indexer import load_index
from src.models import MinimalSource

PAGE = Path(__file__).parent / "page.html"


def create_app(index_dir: str) -> FastAPI:
    """Load the index once, then create the two addresses."""
    refs, bm25 = load_index(index_dir)
    app = FastAPI(title="RAG against the machine")

    @app.get("/")
    def home() -> FileResponse:
        """Show the web page."""
        return FileResponse(PAGE)

    @app.get("/search")
    def search(q: str = Query(min_length=1),
               k: int = Query(10, ge=1)) -> list[MinimalSource]:
        """Return the k best sources of a question."""
        return pipeline.search(refs, bm25, q, k)

    @app.get("/answer")
    def answer(q: str = Query(min_length=1),
               k: int = Query(5, ge=1)) -> dict[str, Any]:
        """Return the answer of a question and its sources."""
        sources = pipeline.search(refs, bm25, q, k)
        if not sources:
            raise HTTPException(404, "no source found for this query")
        text = pipeline.cached_answer(q, sources, index_dir)
        return {"question": q, "answer": text, "sources": sources}

    return app
