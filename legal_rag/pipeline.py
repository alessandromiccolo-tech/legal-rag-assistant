"""Retrieval pipeline for one user: ACL filter -> retrieve -> threshold -> ACL post-check."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from legal_rag.acl import NOT_FOUND, Acl
from legal_rag.audit import AuditLog
from legal_rag.retrieve import Hit, Retriever, apply_threshold


@dataclass
class RetrievalResult:
    user: str
    question: str
    mode: str
    hits: list[Hit]
    acl_drops: list[str] = field(default_factory=list)  # chunk ids; for the audit log only
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return bool(self.hits)

    @property
    def message(self) -> str | None:
        """The one and only message for 'nothing to show', identical for every cause."""
        return None if self.hits else NOT_FOUND


def retrieve_for_user(
    retriever: Retriever,
    acl: Acl,
    user_id: str,
    question: str,
    mode: str = "hybrid",
    k: int = 10,
    thresholds: dict[str, float] | None = None,
    audit: AuditLog | None = None,
    model: str | None = None,
) -> RetrievalResult:
    lat: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        universe = {c.matter_id for c in retriever.chunks}
        matters = acl.matters_for(user_id, universe)
        lat["acl_filter"] = (time.perf_counter() - t0) * 1000

        t = time.perf_counter()
        hits = retriever.search(question, mode, k, matters)
        lat["retrieve"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        hits = apply_threshold(hits, mode, thresholds or {})
        lat["threshold"] = (time.perf_counter() - t) * 1000

        # Second, independent check. Whatever slipped past the filter is removed here.
        t = time.perf_counter()
        allowed, dropped = acl.post_check(user_id, [h.chunk for h in hits])
        ok = {c.chunk_id for c in allowed}
        hits = [h for h in hits if h.chunk.chunk_id in ok]
        lat["acl_post_check"] = (time.perf_counter() - t) * 1000
    except Exception as e:
        if audit:
            lat["total"] = (time.perf_counter() - t0) * 1000
            audit.write(
                user=user_id, question=question, mode=mode, retrieved=[], cited=[],
                latency_ms=lat, model=model, acl_drops=[], outcome="error",
                error=type(e).__name__,
            )  # fmt: skip
        raise

    lat["total"] = (time.perf_counter() - t0) * 1000
    result = RetrievalResult(user_id, question, mode, hits, [c.chunk_id for c in dropped], lat)
    if audit:
        audit.write(
            user=user_id, question=question, mode=mode,
            retrieved=[h.chunk.chunk_id for h in hits], cited=[], latency_ms=lat,
            model=model, acl_drops=result.acl_drops,
            outcome="answered" if hits else "not_found",
        )  # fmt: skip
    return result
