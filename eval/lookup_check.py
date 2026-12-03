"""Supplementary check (added AFTER seeing the main results, retrieval only).

The golden set has no article-number queries, so it cannot show what BM25 is for. These 12
lookup queries ("GDPR Article 33(1)") test that directly. Success = a chunk of the named
article is at rank 1 / in the top 5.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from eval.run_eval import RESULTS, build_env, log
from legal_rag.config import get_settings
from legal_rag.retrieve import MODES

HERE = Path(__file__).resolve().parent


def main() -> None:
    s = get_settings()
    acl, retriever = build_env(s, list(MODES))
    items = [
        json.loads(line)
        for line in (HERE / "lookup.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matters = acl.matters_for("public_user", {c.matter_id for c in retriever.chunks})
    out = {"n": len(items), "modes": {}, "misses": {}}
    for mode in MODES:
        top1 = top5 = 0
        misses = []
        for it in items:
            hits = retriever.search(it["query"], mode, 5, matters)
            ok = [h.chunk.act == it["act"] and h.chunk.article == it["article"] for h in hits]
            top1 += bool(ok and ok[0])
            top5 += any(ok)
            if not any(ok):
                misses.append(it["query"])
        out["modes"][mode] = {
            "top1": round(top1 / len(items), 3),
            "top5": round(top5 / len(items), 3),
        }
        out["misses"][mode] = misses
        log(f"{mode}: top1={top1}/{len(items)} top5={top5}/{len(items)}")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS / f"lookup-{ts}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
