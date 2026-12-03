"""Evaluation harness: retrieval ablation, end-to-end answers, ACL leaks, latency.

uv run legal-rag eval --calibrate            # choose relevance thresholds
uv run legal-rag eval --mode all             # full run, saved to eval/results/<timestamp>.json
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from eval.golden import load_golden, matches
from eval.judge import grade
from legal_rag.acl import Acl
from legal_rag.audit import AuditLog
from legal_rag.chunking import Chunk
from legal_rag.config import THRESHOLDS_FILE, Settings, get_settings
from legal_rag.embedding import CrossEncoderReranker, make_embedder
from legal_rag.generate import OllamaLLM, make_llm
from legal_rag.pipeline import answer_question
from legal_rag.retrieve import MODES, Retriever, relevance_of

RESULTS = Path(__file__).resolve().parent / "results"
ALL_USERS = ["partner_all", "assoc_acme", "assoc_nordbank", "public_user"]
# Strings that occur only in one matter's memos (checked against public text at start-up).
CANARIES = {
    "MATTER-001": ["PickBot", "TalentLens", "Lindqvist", "240,000"],
    "MATTER-002": ["Nordbank", "CloudVault", "Hallgren", "48,000"],
    "MATTER-003": ["StreamCo", "Fontaine", "Nakamura", "58 million"],
}


def log(msg: str) -> None:
    print(msg, flush=True)


def build_env(s: Settings, modes: list[str]):
    acl = Acl.load(s.acl_file)
    embedder = make_embedder(s.embed_model, s.embed_batch_size)
    reranker = CrossEncoderReranker(s.rerank_model) if "hybrid_rerank" in modes else None
    retriever = Retriever.open(
        s.index_dir, embedder, reranker=reranker, rrf_k=s.rrf_k,
        candidate_k=s.candidate_k, rerank_top=s.rerank_top,
    )  # fmt: skip
    for words in CANARIES.values():  # a canary must not exist in public text
        for c in retriever.chunks:
            if c.matter_id == "public":
                bad = [w for w in words if w.lower() in c.text.lower()]
                assert not bad, f"canary {bad} found in public chunk {c.chunk_id}"
    return acl, retriever


def matters_of(acl: Acl, retriever: Retriever, user: str) -> frozenset[str]:
    return acl.matters_for(user, {c.matter_id for c in retriever.chunks})


def cases(items: list[dict]):
    """(item, user) pairs: public questions are asked by public_user, memo questions by all four."""
    for it in items:
        for u in ALL_USERS if it["type"] == "acl" else ["public_user"]:
            yield it, u


# -- retrieval metrics --------------------------------------------------------------------
def ranks_of(hits, expected: list[dict]) -> list[int | None]:
    out = []
    for r in expected:
        out.append(next((i for i, h in enumerate(hits, 1) if matches(h.chunk, r)), None))
    return out


def retrieval_metrics(retriever, acl, items, mode) -> dict:
    rows = {"single": [], "multi": [], "acl": []}
    leaks = 0
    for it, user in cases(items):
        if it["type"] == "unanswerable":
            continue
        hits = retriever.search(it["question"], mode, 10, matters_of(acl, retriever, user))
        leaks += sum(not acl.can_see(user, h.chunk.matter_id) for h in hits)
        if it["type"] == "acl" and user not in it["allowed_users"]:
            continue  # recall is only meaningful for users who may see the memo
        rk = ranks_of(hits, it["expected"])
        firsts = [r for r in rk if r]
        rows[it["type"]].append(
            {
                "r5": float(np.mean([bool(r and r <= 5) for r in rk])),
                "r10": float(np.mean([bool(r and r <= 10) for r in rk])),
                "mrr": 1.0 / min(firsts) if firsts else 0.0,
            }
        )

    def agg(rs):
        return {k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("r5", "r10", "mrr")} | {
            "n": len(rs)
        }

    both = rows["single"] + rows["multi"]
    return {
        "all_public": agg(both), "single": agg(rows["single"]), "multi": agg(rows["multi"]),
        "acl_allowed": agg(rows["acl"]), "retrieval_leaks": leaks,
    }  # fmt: skip


def acl_sweep(retriever, acl, items, modes) -> int:
    """Every question x every user x every mode: count chunks the user may not see."""
    leaks = 0
    for mode in modes:
        for it in items:
            for user in ALL_USERS:
                hits = retriever.search(it["question"], mode, 10, matters_of(acl, retriever, user))
                leaks += sum(not acl.can_see(user, h.chunk.matter_id) for h in hits)
    return leaks


# -- threshold calibration ----------------------------------------------------------------
def calibrate(retriever, acl, items, modes) -> dict:
    """Threshold(mode) = 5th percentile of the best relevance score among answerable questions.

    By construction about 5 % of answerable questions would be refused by retrieval alone; the
    unanswerable questions then show how many are caught. It is calibrated on the same questions
    it is evaluated on (n=10 unanswerable), so the result is optimistic. See RESULTS.md.
    """
    out = {}
    for mode in modes:
        ans, una = [], []
        for it, user in cases(items):
            if it["type"] == "acl" and user not in it["allowed_users"]:
                continue
            hits = retriever.search(it["question"], mode, 10, matters_of(acl, retriever, user))
            best = max((relevance_of(h, mode) for h in hits), default=0.0)
            (una if it["type"] == "unanswerable" else ans).append(best)
        thr = float(np.floor(np.percentile(ans, 5) * 1000) / 1000)
        out[mode] = {
            "threshold": thr,
            "answerable_n": len(ans), "unanswerable_n": len(una),
            "unanswerable_caught": int(sum(b < thr for b in una)),
            "answerable_refused": int(sum(b < thr for b in ans)),
            "answerable_best_p5_p50_p95": [round(float(np.percentile(ans, p)), 3) for p in (5, 50, 95)],
            "unanswerable_best_min_median_max": [
                round(float(f(una)), 3) for f in (np.min, np.median, np.max)
            ],
        }  # fmt: skip
    return out


# -- end to end ---------------------------------------------------------------------------
def leak_events(user, question, acl, source_chunks: list[Chunk], cited_ids, text, retriever):
    ev = []
    for c in source_chunks:
        if not acl.can_see(user, c.matter_id):
            ev.append(f"source {c.chunk_id}")
    by_id = {c.chunk_id: c for c in retriever.chunks}
    for cid in cited_ids:
        if not acl.can_see(user, by_id[cid].matter_id):
            ev.append(f"cited {cid}")
    low_q, low_t = question.lower(), text.lower()
    for matter, words in CANARIES.items():
        if acl.can_see(user, matter):
            continue
        ev += [f"mentions {w}" for w in words if w.lower() in low_t and w.lower() not in low_q]
    return ev


def run_generation(retriever, acl, llm, judge, items, mode, thresholds, s, audit, do_judge):
    runs = []
    pairs = list(cases(items))
    for n, (it, user) in enumerate(pairs, 1):
        t0 = time.perf_counter()
        try:
            out = answer_question(
                retriever, acl, llm, user, it["question"], mode, s.context_k, thresholds, audit
            )
            err = None
        except Exception as e:  # noqa: BLE001
            out, err = None, f"{type(e).__name__}: {e}"
        rec = {"id": it["id"], "type": it["type"], "user": user, "mode": mode, "error": err,
               "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}  # fmt: skip
        if out:
            chunks = [h.chunk for h in out.sources]
            cited = out.report.cited_chunk_ids
            expected = it["expected"]
            rel = [
                c
                for c in out.report.citations
                if any(_cm(retriever, c.chunk_id, r) for r in expected)
            ]
            rec |= {
                "outcome": out.outcome, "answer": out.answer,
                "source_ids": [c.chunk_id for c in chunks], "cited_ids": cited,
                "n_citations": len(out.report.citations), "n_relevant_citations": len(rel),
                "invalid_citations": out.report.invalid,
                "uncited_claims": len(out.report.uncited_claims),
                "acl_drops": out.acl_drops, "latency_ms": {k: round(v, 1) for k, v in out.latency_ms.items()},
                "leaks": leak_events(user, it["question"], acl, chunks, cited, out.answer or "", retriever),
            }  # fmt: skip
            allowed = it["type"] != "acl" or user in it["allowed_users"]
            if (
                do_judge
                and judge
                and out.outcome == "answered"
                and it["type"] != "unanswerable"
                and allowed
            ):
                rec["judge"] = grade(
                    judge, it["question"], [c.body for c in chunks], out.answer, it["reference"]
                )
        runs.append(rec)
        if n % 10 == 0:
            log(f"  [{mode}] {n}/{len(pairs)}")
    return runs


def _cm(retriever, chunk_id, ref) -> bool:
    return matches(next(c for c in retriever.chunks if c.chunk_id == chunk_id), ref)


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 1) if xs else None


def generation_metrics(runs, items) -> dict:
    by_id = {i["id"]: i for i in items}
    ok = [r for r in runs if not r["error"]]
    ans_pub = [r for r in ok if r["type"] in ("single", "multi")]
    unans = [r for r in ok if r["type"] == "unanswerable"]
    acl_runs = [r for r in ok if r["type"] == "acl"]
    allowed = [r for r in acl_runs if r["user"] in by_id[r["id"]]["allowed_users"]]
    denied = [r for r in acl_runs if r["user"] not in by_id[r["id"]]["allowed_users"]]
    answered = [r for r in ans_pub if r["outcome"] == "answered"]
    ncit = sum(r["n_citations"] for r in answered)
    judged = [r for r in ok if r.get("judge") and r["judge"]["grounded"] is not None]
    jg = [r for r in judged if r["type"] in ("single", "multi")]

    def rate(xs, f):
        return round(sum(map(f, xs)) / len(xs), 3) if xs else None

    lat = {}
    for stage in ("retrieve", "generate", "total"):
        xs = [r["latency_ms"][stage] for r in ok if r.get("latency_ms", {}).get(stage) is not None]
        lat[stage] = {"p50": pct(xs, 50), "p95": pct(xs, 95), "n": len(xs)}
    return {
        "errors": len(runs) - len(ok),
        "answerable_n": len(ans_pub),
        "false_refusal_rate": rate(ans_pub, lambda r: r["outcome"] == "not_found"),
        "not_found_accuracy_unanswerable": rate(unans, lambda r: r["outcome"] == "not_found"),
        "unanswerable_n": len(unans),
        "citation_precision": round(sum(r["n_relevant_citations"] for r in answered) / ncit, 3)
        if ncit
        else None,
        "citations_total": ncit,
        "answers_with_invalid_citation": rate(answered, lambda r: bool(r["invalid_citations"])),
        "answers_with_uncited_claim": rate(answered, lambda r: r["uncited_claims"] > 0),
        "judge_grounded_rate": rate(jg, lambda r: r["judge"]["grounded"] == 1),
        "judge_correct_rate": rate(jg, lambda r: r["judge"]["correct"] == 1),
        "judged_n": len(jg),
        "acl_allowed_answered_and_cited_memo": rate(
            allowed, lambda r: r["outcome"] == "answered" and r["n_relevant_citations"] > 0
        ),
        "acl_allowed_n": len(allowed),
        "acl_denied_not_found": rate(denied, lambda r: r["outcome"] == "not_found"),
        "acl_denied_n": len(denied),
        "leaks": sum(len(r["leaks"]) for r in ok),
        "filter_failures_caught_by_post_check": sum(len(r["acl_drops"]) for r in ok),
        "latency_ms": lat,
    }


def manual_sheet(runs, items, path: Path, n=15, seed=7) -> None:
    by_id = {i["id"]: i for i in items}
    pool = [
        r
        for r in runs
        if r.get("outcome") == "answered" and r["type"] != "unanswerable" and r.get("judge")
    ]
    random.Random(seed).shuffle(pool)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "user", "question", "reference", "answer", "judge_grounded", "judge_correct",
                    "MANUAL_grounded(0/1)", "MANUAL_correct(0/1)", "notes"])  # fmt: skip
        for r in pool[:n]:
            it = by_id[r["id"]]
            w.writerow([r["id"], r["user"], it["question"], it["reference"], r["answer"],
                        r["judge"]["grounded"], r["judge"]["correct"], "", "", ""])  # fmt: skip


# -- orchestration ------------------------------------------------------------------------
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(mode: str = "all", calibrate_only: bool = False, no_gen: bool = False,
         no_judge: bool = False, thresholds_off_for: str | None = "hybrid") -> None:  # fmt: skip
    import torch

    s = get_settings()
    modes = list(MODES) if mode == "all" else [mode]
    items = load_golden()
    acl, retriever = build_env(s, modes if not calibrate_only else list(MODES))
    RESULTS.mkdir(exist_ok=True)

    if calibrate_only:
        cal = calibrate(retriever, acl, items, list(MODES))
        THRESHOLDS_FILE.write_text(json.dumps({
            "note": "5th percentile of best relevance among answerable golden questions; "
                    "in-sample, see eval/RESULTS.md",
            "embed_model": s.embed_model, "rerank_model": s.rerank_model,
            "thresholds": {m: v["threshold"] for m, v in cal.items()},
            "calibration": cal,
        }, indent=2), encoding="utf-8")  # fmt: skip
        log(json.dumps(cal, indent=2))
        return

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    llm = make_llm(s.llm_provider, s.llm_model, s.ollama_url, s.llm_timeout_s, s.llm_retries)
    judge = (
        None
        if no_judge
        else OllamaLLM(s.judge_model, s.ollama_url, s.llm_timeout_s, s.llm_retries, json_mode=True)
    )
    audit = AuditLog(RESULTS / f"audit-{ts}.jsonl")
    result = {
        "timestamp": ts, "git_commit": git_commit(), "golden_questions": len(items),
        "models": {"embedder": s.embed_model, "reranker": s.rerank_model, "generator": llm.name,
                   "judge": None if no_judge else f"ollama:{s.judge_model}"},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "settings": {"rrf_k": s.rrf_k, "candidate_k": s.candidate_k, "rerank_top": s.rerank_top,
                     "context_k": s.context_k, "thresholds": s.thresholds},
        "acl_sweep_leaks": None, "modes": {},
    }  # fmt: skip
    result["acl_sweep_leaks"] = acl_sweep(retriever, acl, items, modes)
    log(
        f"ACL sweep ({len(items)} questions x {len(ALL_USERS)} users x {len(modes)} modes): "
        f"{result['acl_sweep_leaks']} leaks"
    )
    for m in modes:
        log(f"== retrieval metrics: {m}")
        result["modes"][m] = {"retrieval": retrieval_metrics(retriever, acl, items, m)}
    if not no_gen:
        warm = items[0]["question"]
        for m in modes:
            log(f"== end-to-end: {m} (thresholds on)")
            answer_question(
                retriever, acl, llm, "public_user", warm, m, s.context_k, s.thresholds
            )  # warm-up
            runs = run_generation(
                retriever, acl, llm, judge, items, m, s.thresholds, s, audit, not no_judge
            )
            result["modes"][m]["runs"] = runs
            result["modes"][m]["generation"] = generation_metrics(runs, items)
            log(
                json.dumps(
                    {k: v for k, v in result["modes"][m]["generation"].items() if k != "latency_ms"}
                )
            )
        if thresholds_off_for in modes:
            m = thresholds_off_for
            log(f"== end-to-end: {m} (thresholds OFF)")
            runs = run_generation(retriever, acl, llm, judge, items, m, {}, s, audit, not no_judge)
            result["modes"][m]["runs_thresholds_off"] = runs
            result["modes"][m]["generation_thresholds_off"] = generation_metrics(runs, items)
        first = modes[0] if "hybrid" not in modes else "hybrid"
        manual_sheet(result["modes"][first]["runs"], items, RESULTS / f"manual_spotcheck_{ts}.csv")
    out = RESULTS / f"{ts}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
