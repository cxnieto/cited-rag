"""SQLite index with two searches: BM25 for exact words and embeddings for meaning, merged by rank."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunk import Chunk, split

RRF_K = 60
BM25_WEIGHT = 0.5
RERANKED = 20
STOPWORDS = frozenset(
    "a an and are at be by can do does for from has have how i in is it its of on or that the this to was what when "
    "where which who why will with you your al cada como con cual cuales cuando cuanta cuantas cuanto cuantos de del "
    "desde donde el ella en entre es esta este hay la las lo los mas me mi o para por que quien se si sin sobre su sus "
    "un una y".split()
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    heading TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL, about TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Embedder(Protocol):
    name: str

    def passages(self, texts: list[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    similarity: float


def tokens(text: str) -> list[str]:
    plain = "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c))
    return re.findall(r"\w+", plain)


class Index:
    def __init__(
        self,
        db: str | Path,
        embedder: Embedder,
        reranker: Callable[[str, list[str]], np.ndarray] | None = None,
    ):
        self.embedder, self.reranker = embedder, reranker
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        if (stored := self.db.execute("SELECT value FROM meta WHERE key = 'model'").fetchone()) is None:
            self.db.execute("INSERT INTO meta VALUES ('model', ?)", (embedder.name,))
        elif stored[0] != embedder.name:
            raise ValueError(f"index was built with {stored[0]}, not {embedder.name}")
        self.db.commit()
        self._load()

    def update(self, folder: str | Path) -> dict[str, int]:
        """Bring the index in line with the folder. Only new and changed files are embedded."""
        root = Path(folder)
        if not root.is_dir():
            raise ValueError(f"not a folder: {folder}")
        known = dict(self.db.execute("SELECT path, sha FROM files"))
        stats = {"added": 0, "changed": 0, "removed": 0, "unchanged": 0}
        seen = set()
        for file in sorted(root.rglob("*.md")):
            path = file.relative_to(root).as_posix()
            if any(part.startswith(".") or part == "node_modules" for part in Path(path).parts):
                continue
            seen.add(path)
            source = file.read_text("utf-8", errors="replace")
            sha = hashlib.sha256(source.encode()).hexdigest()
            if known.get(path) == sha:
                stats["unchanged"] += 1
                continue
            stats["changed" if path in known else "added"] += 1
            chunks = split(path, source)
            vectors = self.embedder.passages([c.indexed for c in chunks]) if chunks else []
            with self.db:
                self.db.execute("DELETE FROM files WHERE path = ?", (path,))
                self.db.execute("INSERT INTO files VALUES (?, ?)", (path, sha))
                self.db.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (c.path, c.heading, c.start, c.end, c.text, c.about, v.tobytes())
                        for c, v in zip(chunks, vectors, strict=True)
                    ],
                )
        gone = set(known) - seen
        with self.db:
            self.db.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in gone])
        stats["removed"] = len(gone)
        self._load()
        return stats

    def _load(self) -> None:
        rows = self.db.execute("SELECT path, heading, start, end, text, about, vector FROM chunks ORDER BY path, start")
        rows = rows.fetchall()
        self.chunks = [Chunk(*row[:6]) for row in rows]
        self._vectors = np.stack([np.frombuffer(row[6], np.float32) for row in rows]) if rows else None
        self._terms = [Counter(t for t in tokens(c.indexed) if t not in STOPWORDS) for c in self.chunks]
        self._lengths = [sum(t.values()) for t in self._terms]
        self._df = Counter(term for terms in self._terms for term in terms)

    def bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self.chunks)
        average = sum(self._lengths) / n or 1
        scores = np.zeros(n)
        for term in set(tokens(query)) & self._df.keys():
            idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
            for i, terms in enumerate(self._terms):
                if tf := terms.get(term):
                    scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self._lengths[i] / average))
        return scores

    def closest(self, query: str) -> float:
        """How near the query is to anything in the documents. Low means they are about something else."""
        return float(np.max(self._vectors @ self.embedder.query(query))) if self.chunks and query.strip() else 0.0

    def search(self, query: str, k: int = 5, mode: str | None = None) -> list[Hit]:
        """'rerank' reads the question next to the 20 best passages of 'hybrid'. It is the default with a reranker."""
        mode = mode or ("rerank" if self.reranker else "hybrid")
        if mode not in ("rerank", "hybrid", "bm25", "dense") or (mode == "rerank" and not self.reranker):
            raise ValueError(f"unknown mode: {mode}")
        if not self.chunks or not query.strip():
            return []
        similarity = self._vectors @ self.embedder.query(query)
        if mode == "dense":
            scores = similarity
        elif mode == "bm25":
            scores = self.bm25(query)
        else:
            scores = BM25_WEIGHT * _rrf(self.bm25(query)) + _rrf(similarity)
        if mode == "rerank":
            best = [i for i in np.argsort(-scores, kind="stable")[: max(k, RERANKED)] if scores[i] > 0]
            if not best:
                return []
            read = self.reranker(query, [self.chunks[i].indexed for i in best])
            order = np.argsort(-read, kind="stable")[:k]
            return [Hit(self.chunks[best[j]], float(read[j]), float(similarity[best[j]])) for j in order]
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i]), float(similarity[i])) for i in order if scores[i] > 0]


def _rrf(scores: np.ndarray) -> np.ndarray:
    """Reciprocal rank fusion. A chunk that a search did not match at all gets nothing from it."""
    ranks = np.empty(len(scores))
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return np.where(scores > 0, 1 / (RRF_K + ranks), 0.0)
