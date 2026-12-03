"""Embedder and reranker interfaces, with real (sentence-transformers) and fake (tests) versions."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from legal_rag.tokenizer import tokenize


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Return L2-normalised float32 vectors, shape (len(texts), dim)."""
        ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = 512
        if device == "cuda":
            self.model.half()

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=16)]


class FakeEmbedder:
    """Deterministic hashed bag-of-tokens vectors. Texts sharing words get similar vectors.

    Used by tests and CI so nothing is downloaded. It is not a quality benchmark.
    """

    name = "fake"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls: list[int] = []  # batch sizes, so tests can assert what was embedded

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        self.calls.append(len(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FakeReranker:
    """Scores by token overlap; deterministic stand-in for the cross-encoder in tests."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) / (len(q) or 1) for t in texts]


def make_embedder(model_name: str, batch_size: int = 16) -> Embedder:
    if model_name == "fake":
        return FakeEmbedder()
    return SentenceTransformerEmbedder(model_name, batch_size)
