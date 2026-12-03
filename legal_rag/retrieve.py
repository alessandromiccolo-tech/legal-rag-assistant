"""Retrieval: BM25, dense, Reciprocal Rank Fusion, optional rerank, relevance threshold."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from legal_rag.chunking import Chunk
from legal_rag.embedding import Embedder, Reranker
from legal_rag.index import load_chunks, open_collection
from legal_rag.tokenizer import tokenize

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float  # the score the final ordering is based on (depends on mode)
    bm25_score: float | None = None
    dense_score: float | None = None  # cosine similarity
    rerank_score: float | None = None
    ranks: dict[str, int] = field(default_factory=dict)  # 1-based rank per retriever


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank(d)), rank from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def relevance_of(hit: Hit, mode: str) -> float:
    """The score the threshold is compared against, per mode (see DECISIONS.md D10)."""
    if mode == "bm25":
        return hit.bm25_score or 0.0
    if mode == "hybrid_rerank" and hit.rerank_score is not None:
        return hit.rerank_score
    return hit.dense_score if hit.dense_score is not None else 0.0


def apply_threshold(hits: list[Hit], mode: str, thresholds: dict[str, float]) -> list[Hit]:
    """Keep hits whose relevance reaches the mode's threshold. No threshold = keep all."""
    thr = thresholds.get(mode)
    if thr is None:
        return hits
    return [h for h in hits if relevance_of(h, mode) >= thr]


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        collection,
        embedder: Embedder,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        candidate_k: int = 50,
        rerank_top: int = 30,
    ) -> None:
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.col = collection
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.rerank_top = rerank_top
        self._lock = threading.Lock()  # guards the BM25 cache
        self._encode_lock = threading.Lock()  # one query at a time on the GPU
        self._bm25_cache: dict[frozenset[str] | None, tuple[BM25Okapi, list[Chunk]]] = {}

    @classmethod
    def open(cls, index_dir: Path, embedder: Embedder, **kw) -> Retriever:
        return cls(
            load_chunks(index_dir), open_collection(index_dir, embedder.name), embedder, **kw
        )

    # -- BM25 -------------------------------------------------------------------------------
    def _bm25_for(self, matters: frozenset[str] | None) -> tuple[BM25Okapi, list[Chunk]]:
        # BM25 is built over the *allowed* chunks only. Document-frequency statistics of the
        # whole corpus would otherwise influence scores of allowed documents (DECISIONS.md D9).
        with self._lock:
            if matters not in self._bm25_cache:
                pool = [c for c in self.chunks if matters is None or c.matter_id in matters]
                tokens = [tokenize(c.text) for c in pool]
                self._bm25_cache[matters] = (BM25Okapi(tokens) if pool else None, pool)  # type: ignore[assignment]
            return self._bm25_cache[matters]

    def bm25_search(self, query: str, k: int, matters: frozenset[str] | None = None) -> list[Hit]:
        bm25, pool = self._bm25_for(matters)
        if not pool:
            return []
        scores = bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [
            Hit(pool[i], float(scores[i]), bm25_score=float(scores[i]), ranks={"bm25": r})
            for r, i in enumerate(order, start=1)
            if scores[i] > 0
        ]

    # -- dense ------------------------------------------------------------------------------
    def _encode_query(self, query: str) -> np.ndarray:
        with self._encode_lock:
            return self.embedder.encode([query])[0]

    def _where(self, matters: frozenset[str] | None) -> dict | None:
        return None if matters is None else {"matter_id": {"$in": sorted(matters)}}

    def dense_search(self, query: str, k: int, matters: frozenset[str] | None = None) -> list[Hit]:
        qv = self._encode_query(query)
        if matters is not None and not matters:
            return []
        res = self.col.query(
            query_embeddings=[qv.tolist()], n_results=k, where=self._where(matters)
        )
        hits = []
        for r, (cid, dist) in enumerate(zip(res["ids"][0], res["distances"][0], strict=True), 1):
            sim = 1.0 - float(dist)  # cosine distance -> cosine similarity
            hits.append(Hit(self.by_id[cid], sim, dense_score=sim, ranks={"dense": r}))
        return hits

    def _dense_scores_for(self, query: str, ids: list[str]) -> dict[str, float]:
        """Cosine similarity of the query to specific chunks (so BM25-only hits get one too)."""
        if not ids:
            return {}
        qv = self._encode_query(query)
        got = self.col.get(ids=ids, include=["embeddings"])
        return {
            cid: float(np.dot(qv, np.asarray(emb)))
            for cid, emb in zip(got["ids"], got["embeddings"], strict=True)
        }

    # -- fusion / rerank --------------------------------------------------------------------
    def search(
        self,
        query: str,
        mode: str = "hybrid",
        k: int = 10,
        matters: frozenset[str] | None = None,
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        if mode == "bm25":
            return self.bm25_search(query, k, matters)[:k]
        if mode == "dense":
            return self.dense_search(query, k, matters)[:k]

        bm = self.bm25_search(query, self.candidate_k, matters)
        de = self.dense_search(query, self.candidate_k, matters)
        fused = rrf([[h.chunk.chunk_id for h in bm], [h.chunk.chunk_id for h in de]], self.rrf_k)
        by_id: dict[str, Hit] = {}
        for h in bm + de:
            cur = by_id.setdefault(h.chunk.chunk_id, Hit(h.chunk, 0.0))
            cur.ranks.update(h.ranks)
            if h.bm25_score is not None:
                cur.bm25_score = h.bm25_score
            if h.dense_score is not None:
                cur.dense_score = h.dense_score
        missing = [cid for cid, h in by_id.items() if h.dense_score is None]
        for cid, sim in self._dense_scores_for(query, missing).items():
            by_id[cid].dense_score = sim
        for cid, h in by_id.items():
            h.score = fused[cid]
        ranked = sorted(by_id.values(), key=lambda h: -h.score)

        if mode == "hybrid":
            return ranked[:k]
        if self.reranker is None:
            raise RuntimeError("hybrid_rerank needs a reranker")
        top = ranked[: self.rerank_top]
        scores = self.reranker.score(query, [h.chunk.text for h in top])
        for h, s in zip(top, scores, strict=True):
            h.rerank_score = s
            h.score = s
        return sorted(top, key=lambda h: -h.score)[:k]
