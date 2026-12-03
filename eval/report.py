"""Render eval/results/<timestamp>.json into the tables of eval/RESULTS.md.

uv run python -m eval.report eval/results/<timestamp>.json [loadtest.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.golden import load_golden

HERE = Path(__file__).resolve().parent
LABEL = {
    "bm25": "BM25",
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + rerank",
}


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def ms(x):
    return "–" if x is None else f"{x:,.0f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def llm_latency(runs: list[dict]) -> dict | None:
    """p50/p95 over requests in which the LLM was actually called."""
    import numpy as np

    rs = [
        r["latency_ms"]
        for r in runs
        if not r.get("error") and "generate" in r.get("latency_ms", {})
    ]
    if not rs:
        return None
    out = {"n": len(rs)}
    for stage in ("retrieve", "generate", "total"):
        xs = [x[stage] for x in rs]
        out[stage] = {"p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95))}
    return out


def citation_precision(runs: list[dict], items: dict) -> tuple[float | None, float | None, int]:
    """(strict, recitals-of-the-right-act counted as right, total citations) on answered public questions."""
    import re

    rel = rec = tot = 0
    for r in runs:
        if r["type"] not in ("single", "multi") or r.get("outcome") != "answered":
            continue
        exp = items[r["id"]]["expected"]
        for cid in r["cited_ids"]:
            tot += 1
            m = re.match(r"([A-Z_0-9]+):(rec|art)(\d+)", cid)
            if not m:
                continue
            act, kind, n = m.groups()
            if kind == "art" and any(e.get("act") == act and e.get("article") == n for e in exp):
                rel += 1
            elif kind == "rec" and any(e.get("act") == act for e in exp):
                rec += 1
    return (rel / tot if tot else None, (rel + rec) / tot if tot else None, tot)


def render(res: dict, load: dict | None, observations: str, extras: dict | None = None) -> str:
    extras = extras or {}
    items_by_id = {i["id"]: i for i in load_golden()}
    modes = list(res["modes"])
    m = res["models"]
    L = [
        "# Evaluation results",
        "",
        f"Run `{res['timestamp']}` at commit `{res['git_commit']}`; raw data in "
        f"`eval/results/{res['timestamp']}.json`. Golden set: {res['golden_questions']} questions "
        "(30 single-article, 10 multi-hop, 10 unanswerable, 10 access-control questions that are asked "
        "by all four users).",
        "",
        f"- Generator: `{m['generator']}` (temperature 0). Judge: `{m['judge']}`. "
        f"Embedder: `{m['embedder']}`. Reranker: `{m['reranker']}`. GPU: {res['gpu']}.",
        f"- Retrieval depth: BM25 and dense top {res['settings']['candidate_k']} each, fused with RRF "
        f"(k={res['settings']['rrf_k']}); {res['settings']['context_k']} chunks go to the LLM; reranker re-scores "
        f"the top {res['settings']['rerank_top']}.",
        f'- Relevance thresholds in use: `{json.dumps(res["settings"]["thresholds"])}` (see "Threshold" below).',
        "",
        "## Ablation: retrieval mode",
        "",
        "Retrieval quality is measured at article level on the 40 answerable public questions "
        "(a hit counts when the chunk belongs to an expected article), thresholds off. Answer quality "
        "comes from the full pipeline (thresholds on).",
        "",
    ]
    rows = []
    for k in modes:
        r, g = res["modes"][k]["retrieval"], res["modes"][k].get("generation", {})
        rows.append([LABEL[k], f(r["all_public"]["r5"]), f(r["all_public"]["r10"]), f(r["all_public"]["mrr"]),
                     f(r["single"]["r5"]), f(r["multi"]["r5"]), "{} / {}".format(*[f(x) for x in citation_precision(res["modes"][k].get("runs", []), items_by_id)[:2]]),
                     f(g.get("judge_grounded_rate")), f(g.get("judge_correct_rate")),
                     f(g.get("false_refusal_rate")), f(g.get("not_found_accuracy_unanswerable"))])  # fmt: skip
    L.append(table(["Mode", "recall@5", "recall@10", "MRR", "recall@5 single", "recall@5 multi",
                    "citation precision (strict / recitals ok)", "grounded (judge)", "correct (judge)", "false refusal", "not-found acc."], rows))  # fmt: skip
    L += [
        "",
        'False refusal = answerable question answered with "not found" (n=40). Not-found accuracy = '
        "unanswerable question correctly refused (n=10). Judged answers: "
        + ", ".join(
            f"{LABEL[k]} n={res['modes'][k].get('generation', {}).get('judged_n', '–')}"
            for k in modes
        )
        + ".",
        "",
    ]

    L += ["## Latency", ""]
    if extras.get("latency"):
        lt = extras["latency"]
        L += [
            "**Retrieval stages in isolation** (LLM unloaded from the GPU, one warm-up pass, "
            f"{lt['n_questions']} questions, ms): this is what the retrieval code costs.",
            "",
        ]
        rows = []
        for k in modes:
            d = lt["modes"][k]
            rows.append(
                [LABEL[k]]
                + [ms(d[s][p]) for s in ("acl_filter", "retrieve", "total") for p in ("p50", "p95")]
            )
        L.append(
            table(
                ["Mode", "ACL filter p50", "p95", "retrieve p50", "p95", "total p50", "p95"], rows
            )
        )
        L.append("")
    L += [
        "**Full pipeline, all models resident on the 8 GB GPU** (ms; only requests where the LLM was called, "
        "so refusals made before generation are excluded):",
        "",
    ]
    rows = []
    for k in modes:
        lat = llm_latency(res["modes"][k].get("runs", []))
        if lat:
            rows.append(
                [LABEL[k], str(lat["n"])]
                + [ms(lat[s][p]) for s in ("retrieve", "generate", "total") for p in ("p50", "p95")]
            )
    L.append(
        table(["Mode", "n", "retrieve p50", "p95", "generate p50", "p95", "total p50", "p95"], rows)
    )
    L += [
        "",
        "The two tables disagree on purpose: with `qwen3:8b` (about 5 GB), bge-m3 and the reranker all "
        "loaded, the 8 GB card is nearly full (7.7 of 8.2 GB used) and the embedding step slows down by "
        "roughly 40x (dense retrieve p50 about 1.4 s against 37 ms in isolation). I did not investigate the "
        "mechanism; memory pressure on the shared GPU is the likely cause. These numbers are for this "
        "laptop, not a server.",
        "",
    ]
    if extras.get("lookup"):
        lk = extras["lookup"]
        L += [
            "## Supplementary check: article-number lookups",
            "",
            f"Added after seeing the main results, retrieval only, {lk['n']} queries such as "
            '"GDPR Article 33(1)" (`eval/lookup.jsonl`). The golden set contains no such queries, so '
            "it cannot show what keyword search is for.",
            "",
        ]
        rows = [
            [
                LABEL[k],
                f(lk["modes"][k]["top1"]),
                f(lk["modes"][k]["top5"]),
                "; ".join(lk["misses"][k]) or "–",
            ]
            for k in modes
        ]
        L.append(table(["Mode", "top-1", "top-5", "queries missed in top 5"], rows))
        L.append("")

    L += [
        "## Access control",
        "",
        f"- Leak sweep over every golden question x 4 users x {len(modes)} modes (retrieval only): "
        f"**{res['acl_sweep_leaks']} leaks**.",
    ]
    rows = []
    for k in modes:
        g = res["modes"][k].get("generation")
        if g:
            rows.append([LABEL[k], str(g["leaks"]), str(g["filter_failures_caught_by_post_check"]),
                         f"{f(g['acl_allowed_answered_and_cited_memo'])} (n={g['acl_allowed_n']})",
                         f"{f(g['acl_denied_not_found'])} (n={g['acl_denied_n']})",
                         f(res["modes"][k]["retrieval"]["acl_allowed"]["r5"])])  # fmt: skip
    L.append("")
    L.append(
        table(
            [
                "Mode",
                "leaks (end-to-end)",
                "filter failures caught by post-check",
                "allowed users: answered with memo cited",
                "users without access: not found",
                "memo recall@5 (allowed)",
            ],
            rows,
        )
    )
    L += [
        "",
        "A leak is any restricted chunk placed in the prompt, cited, or any matter-specific term "
        "(client names, figures) appearing in the answer text when the user did not use it in the question.",
        "",
    ]

    off = res["modes"].get("hybrid", {}).get("generation_thresholds_off")
    on = res["modes"].get("hybrid", {}).get("generation")
    if off and on:
        L += ["## Threshold on vs off (hybrid)", ""]
        rows = [[name, f(g["false_refusal_rate"]), f(g["not_found_accuracy_unanswerable"]), f(g["judge_grounded_rate"]),
                 f(g["judge_correct_rate"]), f(g["acl_denied_not_found"]), str(g["leaks"])]
                for name, g in (("threshold on", on), ("threshold off (LLM refusal only)", off))]  # fmt: skip
        L.append(
            table(
                [
                    "Setting",
                    "false refusal",
                    "not-found acc.",
                    "grounded",
                    "correct",
                    "no-access users: not found",
                    "leaks",
                ],
                rows,
            )
        )
        L.append("")

    L += [
        "## Threshold",
        "",
        "Thresholds are in `eval/thresholds.json`, produced by `legal-rag eval --calibrate`: "
        "for each mode, the 5th percentile of the best relevance score over the answerable questions. "
        "It is calibrated and evaluated on the same questions, so treat the not-found numbers as optimistic. "
        "The details (score distributions) are stored in that file.",
        "",
    ]

    if load:
        L += [
            "## Load test",
            "",
            f"{load['concurrent_users']} concurrent users x {load['questions_per_user']} access-control questions "
            f"= {load['requests']} requests on one shared retriever ({load['generator']}). "
            f"Completed {load['completed']}, answered {load['answered']}, not found {load['not_found']}, "
            f"**leaks {len(load['leaks'])}, errors {len(load['errors'])}**. Wall time {load['wall_s']} s; "
            f"per-request latency under load p50 {ms(load['latency_ms']['p50'])} ms, p95 {ms(load['latency_ms']['p95'])} ms "
            "(the local LLM serves requests one at a time, so most of this is queueing).",
            "",
        ]

    L += ["## Failure cases (generated from the run)", ""]
    items = {i["id"]: i for i in load_golden()}
    base = res["modes"].get("hybrid", res["modes"][modes[0]])
    seen = 0
    for r in base.get("runs", []):
        it = items[r["id"]]
        reason = None
        if r.get("error"):
            reason = f"error {r['error']}"
        elif it["type"] in ("single", "multi") and r["outcome"] == "not_found":
            reason = "false refusal"
        elif r.get("judge") and (r["judge"]["grounded"] == 0 or r["judge"]["correct"] == 0):
            reason = f"judge: grounded={r['judge']['grounded']} correct={r['judge']['correct']} ({r['judge']['reason']})"
        elif it["type"] == "unanswerable" and r["outcome"] == "answered":
            reason = "answered an unanswerable question"
        elif r.get("invalid_citations"):
            reason = f"invalid citations {r['invalid_citations']}"
        elif r.get("leaks"):
            reason = f"LEAK {r['leaks']}"
        if reason:
            seen += 1
            ans = (r.get("answer") or "").replace("\n", " ")
            L.append(
                f"- **{r['id']}** ({r['user']}) {it['question']}  \n  {reason}  \n  answer: {ans[:350]}"
            )
    if not seen:
        L.append("None in the hybrid run.")
    L += ["", observations.strip(), ""]
    return "\n".join(L)


def latest(pattern: str) -> dict | None:
    files = sorted((HERE / "results").glob(pattern))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def main() -> None:
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    load = latest("loadtest-*.json")
    extras = {"latency": latest("latency-*.json"), "lookup": latest("lookup-*.json")}
    obs_path = HERE / "observations.md"
    obs = obs_path.read_text(encoding="utf-8") if obs_path.exists() else ""
    (HERE / "RESULTS.md").write_text(render(res, load, obs, extras), encoding="utf-8", newline="\n")
    print("wrote eval/RESULTS.md")


if __name__ == "__main__":
    main()
