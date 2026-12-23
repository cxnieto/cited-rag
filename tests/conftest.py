import hashlib

import numpy as np
import pytest

from cited_rag.index import Index, tokens


class HashEmbedder:
    """Bag of words hashed into a vector: same words, same direction. Keeps the tests offline."""

    name = "hash"

    def __init__(self):
        self.calls = 0

    def passages(self, texts):
        self.calls += len(texts)
        return np.stack([self.query(t) for t in texts])

    def query(self, text):
        vector = np.zeros(512, np.float32)
        for token in tokens(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 512] += 1
        return vector / (np.linalg.norm(vector) or 1)


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "robot.md").write_text(
        "# Robot\n\nA small robot that delivers parcels at night in the city.\n\n"
        "## Battery\n\nThe battery lasts 8 hours and charges in 45 minutes.\n",
        "utf-8",
    )
    (folder / "sub" / "candle.md").write_text("# Candle\n\nKeep the candle lit until dawn.\n", "utf-8")
    return folder


@pytest.fixture
def index(docs, embedder):
    index = Index(":memory:", embedder)
    index.update(docs)
    return index
