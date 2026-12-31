"""Two models that read a pair of texts together: one says how well a passage answers a question, the other whether a
passage says what a sentence claims. Slower than comparing embeddings, so they only see a few passages."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .embed import download

RERANKER = (
    "mmarco-mMiniLMv2-L12-H384-v1",
    "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825",
    {
        "model.onnx": (
            "onnx/model_quint8_avx2.onnx",
            "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
        ),
        "tokenizer.json": ("tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"),
    },
)
ENTAILMENT = (
    "mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "https://huggingface.co/Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7/resolve/0864ced79bf1ef851bfaf9dd9de0aa54d735d9d0",
    {
        "model.onnx": ("onnx/model_fp16.onnx", "a8aa1307f5119d313f4bfe1677db8d99c7eb7cad0a0cb4ef0a2725a74d7d1956"),
        "tokenizer.json": ("tokenizer.json", "e23095eb61ba944c7be3a5d3e8ec19e37ce7ced0daa03550bde03e83c21b3f8a"),
    },
)


def models_dir() -> Path:
    return Path(os.environ.get("CITED_RAG_MODELS", Path.home() / ".cache" / "cited-rag"))


class CrossEncoder:
    """Loaded on first use, so indexing a folder does not wait for models it does not need."""

    def __init__(self, spec: tuple[str, str, dict[str, tuple[str, str]]], cut: str):
        self.name, self._repo, self._files = spec
        self._cut = cut
        self._session = None

    def _load(self) -> None:
        import onnxruntime
        from tokenizers import Tokenizer

        folder = download(models_dir() / self.name, self._repo, self._files)
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(512, strategy=self._cut)
        pad = next(t for t in ("<pad>", "[PAD]") if self._tokenizer.token_to_id(t) is not None)
        self._tokenizer.enable_padding(pad_id=self._tokenizer.token_to_id(pad), pad_token=pad)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def __call__(self, pairs: list[tuple[str, str]], batch: int = 8) -> np.ndarray:
        if self._session is None:
            self._load()
        out = []
        for i in range(0, len(pairs), batch):
            encoded = self._tokenizer.encode_batch(pairs[i : i + batch])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], np.int64),
            }
            out.append(self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0])
        return np.concatenate(out).astype(np.float32)


class Reranker:
    def __init__(self) -> None:
        self._model = CrossEncoder(RERANKER, "only_second")

    def __call__(self, question: str, passages: list[str]) -> np.ndarray:
        return self._model([(question, p) for p in passages])[:, 0]


class Entailment:
    def __init__(self) -> None:
        self._model = CrossEncoder(ENTAILMENT, "only_first")

    def __call__(self, passages: list[str], claim: str) -> tuple[np.ndarray, np.ndarray]:
        """For each passage, how likely it is that it says the claim, and that it says the opposite."""
        logits = self._model([(p, claim) for p in passages])
        odds = np.exp(logits - logits.max(1, keepdims=True))
        odds /= odds.sum(1, keepdims=True)
        return odds[:, 0], odds[:, 2]
