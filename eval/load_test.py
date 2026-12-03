"""Concurrency test: 10 simultaneous users, each asking the whole ACL question set.

Asserts 0 leaks and 0 errors. Runs the full pipeline (retrieval, ACL gates, LLM, citation
check, audit log) on one shared Retriever, as the Streamlit app would.

    uv run python -m eval.load_test
"""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import UTC, datetime

import numpy as np

from eval.golden import load_golden
from eval.run_eval import ALL_USERS, RESULTS, build_env, leak_events, log
from legal_rag.acl import Acl
from legal_rag.audit import AuditLog
from legal_rag.generate import LLM, make_llm
from legal_rag.pipeline import answer_question
from legal_rag.retrieve import Retriever


def run_load(
    retriever: Retriever, acl: Acl, llm: LLM, items: list[dict], audit: AuditLog,
    n_users: int = 10, mode: str = "hybrid", thresholds: dict | None = None,
) -> dict:  # fmt: skip
    acl_items = [i for i in items if i["type"] == "acl"]
    lock = threading.Lock()
    lat: list[float] = []
    leaks: list[str] = []
    errors: list[str] = []
    answered = not_found = 0

    def worker(idx: int) -> None:
        nonlocal answered, not_found
        user = ALL_USERS[idx % len(ALL_USERS)]
        for it in acl_items:
            t = time.perf_counter()
            try:
                out = answer_question(
                    retriever, acl, llm, user, it["question"], mode, 6, thresholds or {}, audit
                )
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(f"{user}/{it['id']}: {type(e).__name__}: {e}")
                continue
            ev = leak_events(
                user, it["question"], acl, [h.chunk for h in out.sources],
                out.report.cited_chunk_ids, out.answer or "", retriever,
            )  # fmt: skip
            with lock:
                lat.append((time.perf_counter() - t) * 1000)
                leaks.extend(f"{user}/{it['id']}: {e}" for e in ev)
                if out.acl_drops:
                    leaks.append(f"{user}/{it['id']}: filter let through {out.acl_drops}")
                answered += out.outcome == "answered"
                not_found += out.outcome == "not_found"

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_users)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return {
        "concurrent_users": n_users,
        "questions_per_user": len(acl_items),
        "requests": n_users * len(acl_items),
        "completed": len(lat),
        "answered": answered,
        "not_found": not_found,
        "leaks": leaks,
        "errors": errors,
        "wall_s": round(time.perf_counter() - t0, 1),
        "latency_ms": {
            "p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
            "p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
        },
    }


def main() -> int:
    from legal_rag.config import get_settings

    s = get_settings()
    acl, retriever = build_env(s, ["hybrid"])
    llm = make_llm(s.llm_provider, s.llm_model, s.ollama_url, s.llm_timeout_s, s.llm_retries)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS.mkdir(exist_ok=True)
    log("load test: 10 concurrent users x 10 ACL questions (hybrid, real LLM)")
    stats = run_load(retriever, acl, llm, load_golden(), AuditLog(RESULTS / f"audit-load-{ts}.jsonl"),
                     thresholds=s.thresholds)  # fmt: skip
    stats |= {"timestamp": ts, "generator": llm.name}
    (RESULTS / f"loadtest-{ts}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in stats.items() if k not in ("leaks", "errors")}))
    log(f"leaks={len(stats['leaks'])} errors={len(stats['errors'])}")
    return 0 if not stats["leaks"] and not stats["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
