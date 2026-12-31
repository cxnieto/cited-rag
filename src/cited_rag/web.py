from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answer import Entails, answer
from .index import Index


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def create_app(index: Index, llm: Callable[[list[dict]], str] | None = None, entails: Entails | None = None) -> FastAPI:
    app = FastAPI(title="cited-rag")
    page = (Path(__file__).parent / "page.html").read_text("utf-8")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return page

    @app.get("/api/status")
    def status() -> dict:
        return {"files": len({c.path for c in index.chunks}), "chunks": len(index.chunks)}

    @app.post("/api/ask")
    def ask(body: Question) -> dict:
        result = answer(body.question, index, llm, entails=entails)
        return {
            "status": result.status,
            "note": result.note,
            "sentences": [asdict(s) for s in result.sentences],
            "dropped": [asdict(s) for s in result.dropped],
            "passages": [
                {"ref": h.chunk.ref, "heading": h.chunk.heading, "text": h.chunk.text, "similarity": h.similarity}
                for h in result.passages
            ],
        }

    return app
