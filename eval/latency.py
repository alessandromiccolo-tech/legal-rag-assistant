"""Retrieval-stage latency in isolation (LLM unloaded from the GPU), per retrieval mode.

    uv run python -m eval.latency
Stages come from the same timers the app uses (acl_filter, retrieve, acl_post_check, total).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np

from eval.golden import load_golden
from eval.run_eval import RESULTS, build_env, log
from legal_rag.config import get_settings
from legal_rag.pipeline import retrieve_for_user
from legal_rag.retrieve import MODES


def main() -> None:
    import torch

    s = get_settings()
    acl, retriever = build_env(s, list(MODES))
    questions = [i["question"] for i in load_golden()]
    out = {"timestamp": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"), "n_questions": len(questions),
           "gpu": torch.cuda.get_device_name(0), "note": "LLM unloaded; one warm-up pass, then one measured pass; user=public_user; thresholds off",
           "modes": {}}  # fmt: skip
    for mode in MODES:
        for q in questions[:5]:
            retrieve_for_user(retriever, acl, "public_user", q, mode, 10)
        lat: dict[str, list[float]] = {}
        for q in questions:
            r = retrieve_for_user(retriever, acl, "public_user", q, mode, 10)
            for k, v in r.latency_ms.items():
                lat.setdefault(k, []).append(v)
        out["modes"][mode] = {
            k: {
                "p50": round(float(np.percentile(v, 50)), 1),
                "p95": round(float(np.percentile(v, 95)), 1),
            }
            for k, v in lat.items()
        }
        log(
            f"{mode}: retrieve p50={out['modes'][mode]['retrieve']['p50']} p95={out['modes'][mode]['retrieve']['p95']} ms"
        )
    (RESULTS / f"latency-{out['timestamp']}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
