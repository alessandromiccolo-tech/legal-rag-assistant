"""Parse [n] markers, map them to retrieved chunks, and validate them.

Two kinds of problem are flagged:
  * invalid citations: a marker whose number matches no source we gave the model;
  * uncited claims: a sentence that looks like a legal claim but carries no marker.

"Looks like a legal claim" is a deliberate, simple heuristic (see CLAIM_PATTERN): modal verbs of
obligation or permission, rights, penalties and amounts, and numeric deadlines. It will miss
some claims and flag some non-claims; it is a tripwire, not a proof of faithfulness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from legal_rag.chunking import Chunk
from legal_rag.generate import INSUFFICIENT

_MARKER = re.compile(r"\[(\d+(?:\s*(?:,|–|-)\s*\d+)*)\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

CLAIM_PATTERN = re.compile(
    r"\b(shall|must|may not|may|required?|obliged?|obligations?|entitled|right to|prohibited|"
    r"prohibits?|liable|liability|fines?|fined|penalt\w+|applies|apply|applicable|"
    r"within\s+\d+|\d+\s*(?:hours?|days?|weeks?|months?|years?|%|per ?cent)|eur\s?[\d,.]+|"
    r"article\s+\d+)\b",
    re.I,
)
_NOT_A_CLAIM = re.compile(
    r"(do(?:es)? not (?:cover|contain|address|answer)|not covered|no (?:information|source))", re.I
)


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: str
    label: str
    act: str
    article: str | None
    paragraph: str | None
    title: str
    url: str
    matter_id: str


@dataclass
class CitationReport:
    citations: list[Citation] = field(default_factory=list)  # in order of first appearance
    invalid: list[int] = field(default_factory=list)  # numbers that match no source
    uncited_claims: list[str] = field(default_factory=list)
    refused: bool = False  # the model said the sources do not answer

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.uncited_claims

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [c.chunk_id for c in self.citations]


def _numbers(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", group):
        m = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", part.strip())
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            out.extend(range(lo, hi + 1) if lo <= hi and hi - lo < 20 else [lo, hi])
        else:
            out.append(int(part))
    return out


def parse_markers(text: str) -> list[int]:
    nums: list[int] = []
    for m in _MARKER.finditer(text):
        nums.extend(_numbers(m.group(1)))
    return nums


_LEADING_MARKERS = re.compile(r"^((?:\s*\[\d+(?:\s*(?:,|–|-)\s*\d+)*\]\s*[.,;:]?)+)\s*(.*)$", re.S)


def split_sentences(text: str) -> list[str]:
    """Sentences, with citation markers that follow a full stop (". [1] Next...") glued back
    onto the sentence they belong to."""
    pieces = [p.strip() for p in _SPLIT.split(text) if p and p.strip()]
    out: list[str] = []
    for p in pieces:
        m = _LEADING_MARKERS.match(p)
        if m and out:
            out[-1] += " " + m.group(1).strip()
            p = m.group(2).strip()
            if not p:
                continue
        out.append(p)
    return out


def is_claim(sentence: str) -> bool:
    body = _MARKER.sub("", sentence).strip()
    if len(body.split()) < 4 or _NOT_A_CLAIM.search(body):
        return False
    return bool(CLAIM_PATTERN.search(body))


def validate(answer: str, sources: list[Chunk]) -> CitationReport:
    """`sources[i]` is the chunk shown to the model as source number i+1."""
    report = CitationReport()
    if answer.strip() == INSUFFICIENT:
        report.refused = True
        return report
    seen: set[int] = set()
    for n in parse_markers(answer):
        if n in seen:
            continue
        seen.add(n)
        if not 1 <= n <= len(sources):
            report.invalid.append(n)
            continue
        c = sources[n - 1]
        report.citations.append(
            Citation(
                n,
                c.chunk_id,
                c.label,
                c.act,
                c.article,
                c.paragraph,
                c.title,
                c.source_url,
                c.matter_id,
            )  # fmt: skip
        )
    for s in split_sentences(answer):
        if is_claim(s) and not _MARKER.search(s):
            report.uncited_claims.append(s)
    return report
