from __future__ import annotations

import argparse
import os
import sys

from .answer import answer
from .embed import E5
from .index import Index
from .judge import Entailment, Reranker
from .llm import LLM


def main(argv: list[str] | None = None, embedder=None) -> int:
    light = embedder is not None or os.environ.get("CITED_RAG_LIGHT") == "1"
    parser = argparse.ArgumentParser(prog="cited-rag", description="Ask a folder of Markdown and get cited answers.")
    parser.add_argument("--db", default="cited-rag.db", help="index file")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index", help="index a folder, only new and changed files")
    p.add_argument("folder")
    p = sub.add_parser("search", help="show the closest passages")
    p.add_argument("query")
    p.add_argument("--mode", choices=["rerank", "hybrid", "bm25", "dense"])
    p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p = sub.add_parser("serve", help="open the web page")
    p.add_argument("--port", type=int, default=8000)
    ns = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        index = Index(ns.db, embedder or E5(), None if light else Reranker())
        entails = None if light else Entailment()
        if ns.command == "index":
            stats = index.update(ns.folder)
            print(", ".join(f"{n} {name}" for name, n in stats.items()), f"({len(index.chunks)} passages)")
        elif ns.command == "search":
            for hit in index.search(ns.query, ns.k, ns.mode):
                print(f"{hit.chunk.ref}  {hit.chunk.heading}  ({hit.similarity:.2f})")
        elif ns.command == "ask":
            result = answer(ns.question, index, LLM(), entails=entails)
            print(result.text or result.note)
            for i, hit in enumerate(result.passages, 1):
                print(f"  [{i}] {hit.chunk.ref}  {hit.chunk.heading}")
            for sentence in result.dropped:
                print(f"  removed: {sentence.text} ({sentence.problem})")
            return 0 if result.status == "answered" else 1
        else:
            import uvicorn

            from .web import create_app

            uvicorn.run(create_app(index, LLM(), entails), port=ns.port)
        return 0
    except (OSError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
