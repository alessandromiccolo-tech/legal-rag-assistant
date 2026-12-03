"""Load the golden set and check it against the corpus text (the 'hand-check', made mechanical).

Every answerable question names the article(s) that answer it and one or more `evidence`
strings. `verify` fails if an evidence string does not occur in the text of the expected
article(s)/memo, so a typo or a wrong article number cannot hide in the set.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from legal_rag.chunking import Chunk

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"
TYPES = ("single", "multi", "unanswerable", "acl")
MINIMUM = {"single": 30, "multi": 10, "unanswerable": 10, "acl": 10}


def load_golden(path: Path = GOLDEN) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def matches(chunk: Chunk, ref: dict) -> bool:
    """Does this chunk belong to the expected reference (article level, or the memo)?"""
    if "memo" in ref:
        return chunk.unit_type == "memo" and chunk.doc_id == ref["memo"]
    if chunk.unit_type != "article" or chunk.act != ref["act"] or chunk.article != ref["article"]:
        return False
    return ref.get("paragraph") is None or chunk.paragraph == ref["paragraph"]


def expected_text(item: dict, chunks: list[Chunk]) -> str:
    return norm(" ".join(c.body for r in item["expected"] for c in chunks if matches(c, r)))


def verify(items: list[dict], chunks: list[Chunk]) -> list[str]:
    problems: list[str] = []
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    counts = Counter(i["type"] for i in items)
    for t, n in MINIMUM.items():
        if counts[t] < n:
            problems.append(f"only {counts[t]} '{t}' questions, need {n}")
    for it in items:
        if it["type"] not in TYPES:
            problems.append(f"{it['id']}: unknown type")
            continue
        if it["type"] == "unanswerable":
            if it["expected"]:
                problems.append(f"{it['id']}: unanswerable must have no expected refs")
            continue
        if not it["expected"] or not it.get("reference") or not it.get("evidence"):
            problems.append(f"{it['id']}: needs expected, reference and evidence")
            continue
        for r in it["expected"]:
            if not any(matches(c, r) for c in chunks):
                problems.append(f"{it['id']}: expected {r} does not exist in the corpus")
        text = expected_text(it, chunks)
        for ev in it["evidence"]:
            if norm(ev) not in text:
                problems.append(f"{it['id']}: evidence {ev!r} not in the expected text")
        if it["type"] == "acl" and not it.get("allowed_users"):
            problems.append(f"{it['id']}: acl question needs allowed_users")
    return problems
