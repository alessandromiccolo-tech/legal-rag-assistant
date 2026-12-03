"""A small legal-aware tokenizer for BM25.

Plain word tokens lose the thing lawyers search by: "Article 17" and "17(1)". On top of the
words we emit compound tokens:

    "Article 17"      -> art17
    "Art. 17(1)"      -> art17, art17(1), 17(1)
    "17(1)(a)"        -> 17(1), 17(1)(a)
    "Articles 25 to 39" is left as words (a range is not a reference to one article).
"""

from __future__ import annotations

import re

_STOP = frozenset(
    "a an and are as at be by for from has have in into is it its of on or that the their "
    "there these this to was were which who will with shall".split()
)
_ART = re.compile(r"\b(?:article|art)s?\.?\s*(\d+)(?:\((\d+)\))?(?:\(([a-z])\))?", re.I)
_REF = re.compile(r"\b(\d+)\((\d+)\)(?:\(([a-z])\))?")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks: list[str] = []
    for m in _ART.finditer(text):
        n, p, pt = m.group(1), m.group(2), m.group(3)
        toks.append(f"art{n}")
        if p:
            toks.append(f"art{n}({p})")
            toks.append(f"{n}({p})")
            if pt:
                toks.append(f"{n}({p})({pt})")
    for m in _REF.finditer(text):
        n, p, pt = m.group(1), m.group(2), m.group(3)
        toks.append(f"{n}({p})")
        if pt:
            toks.append(f"{n}({p})({pt})")
    toks.extend(w for w in _WORD.findall(text) if w not in _STOP)
    return toks
