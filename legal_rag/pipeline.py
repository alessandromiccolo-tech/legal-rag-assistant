"""Retrieval pipeline for one user: ACL filter -> retrieve -> threshold -> ACL post-check."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from legal_rag.acl import NOT_FOUND, Acl
from legal_rag.audit import AuditLog
from legal_rag.citations import CitationReport, validate
from legal_rag.generate import (
    DISCLAIMER,
    LLM,
    SYSTEM_PROMPT,
    LLMError,
    build_user_prompt,
)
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


@dataclass
class AnswerResult:
    user: str
    question: str
    mode: str
    outcome: str  # answered | not_found
    answer: str | None  # None when not found
    report: CitationReport
    sources: list[Hit]  # exactly what the model saw, numbered 1..n in this order
    acl_drops: list[str]
    latency_ms: dict[str, float]
    model: str

    @property
    def message(self) -> str | None:
        return NOT_FOUND if self.outcome == "not_found" else None

    @property
    def disclaimer(self) -> str | None:
        return DISCLAIMER if self.outcome == "answered" else None


def answer_question(
    retriever: Retriever,
    acl: Acl,
    llm: LLM,
    user_id: str,
    question: str,
    mode: str = "hybrid",
    context_k: int = 6,
    thresholds: dict[str, float] | None = None,
    audit: AuditLog | None = None,
) -> AnswerResult:
    t0 = time.perf_counter()
    res = retrieve_for_user(retriever, acl, user_id, question, mode, context_k, thresholds)
    lat = dict(res.latency_ms)
    drops = list(res.acl_drops)

    def finish(outcome, answer, report, hits, error=None) -> AnswerResult:
        lat["total"] = (time.perf_counter() - t0) * 1000
        if audit:
            audit.write(
                user=user_id, question=question, mode=mode,
                retrieved=[h.chunk.chunk_id for h in res.hits], cited=report.cited_chunk_ids,
                latency_ms=lat, model=llm.name, acl_drops=drops,
                outcome="error" if error else outcome, error=error,
            )  # fmt: skip
        return AnswerResult(
            user_id, question, mode, outcome, answer, report, hits, drops, lat, llm.name
        )

    if not res.hits:
        return finish("not_found", None, CitationReport(), [])

    # The gate right before generation: only chunks this user may see are put in the prompt.
    allowed, dropped = acl.post_check(user_id, [h.chunk for h in res.hits])
    drops += [c.chunk_id for c in dropped]
    ok = {c.chunk_id for c in allowed}
    hits = [h for h in res.hits if h.chunk.chunk_id in ok]
    if not hits:
        return finish("not_found", None, CitationReport(), [])
    chunks = [h.chunk for h in hits]

    t = time.perf_counter()
    try:
        text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, chunks))
        if not text.strip():
            raise LLMError("empty response from the model")
    except Exception as e:
        lat["generate"] = (time.perf_counter() - t) * 1000
        finish("error", None, CitationReport(), hits, error=type(e).__name__)
        raise
    lat["generate"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    report = validate(text, chunks)
    lat["citations"] = (time.perf_counter() - t) * 1000
    if report.refused:
        return finish("not_found", None, report, [])
    return finish("answered", text, report, hits)
