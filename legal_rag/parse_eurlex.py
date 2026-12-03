"""Parse the official XHTML of an EU act into structured legal units.

A unit is one recital, or one numbered paragraph of an article, or (for articles that have
no numbered paragraphs, e.g. definitions) the whole article body.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from legal_rag.acts import ACTS

_PARA_ID = re.compile(r"^\d{3}\.\d{3}$")
_LEAD_NUM = re.compile(r"^\(?(\d+)[.)]\s+")


@dataclass(frozen=True)
class Unit:
    act: str
    unit_type: str  # "recital" | "article"
    number: str  # recital number or article number, as a string ("17")
    title: str  # article title; empty for recitals
    paragraph: str | None  # "1", "2", ... or None when the unit is a whole article body
    text: str
    anchor: str  # HTML id on the EUR-Lex page, e.g. "art_17" or "017.001"

    @property
    def source_url(self) -> str:
        return f"{ACTS[self.act].url}#{self.anchor}"


def _clean(s: str) -> str:
    return re.sub(r"[ \t\xa0  ]+", " ", s).strip()


def _lines(el: Tag) -> list[str]:
    """Flatten a block into text lines. Tables become '(a) text' lines."""
    out: list[str] = []
    for ch in el.children:
        if not isinstance(ch, Tag):
            continue
        if ch.name == "p":
            t = _clean(ch.get_text(" "))
            if t:
                out.append(t)
        elif ch.name == "table":
            for tr in ch.find_all("tr", recursive=True):
                if tr.find_parent("tr") is not None and tr.find_parent("table") is not ch:
                    continue  # nested rows are handled by the recursive call below
                cells = tr.find_all("td", recursive=False)
                if len(cells) == 2:
                    label = _clean(cells[0].get_text(" "))
                    sub = _lines(cells[1])
                    if sub:
                        out.append(f"{label} {sub[0]}".strip())
                        out.extend(sub[1:])
                else:
                    for c in cells:
                        out.extend(_lines(c))
        elif ch.name in ("div", "td", "blockquote"):
            out.extend(_lines(ch))
    return out


def _strip_notes(soup: BeautifulSoup) -> None:
    # inline footnote markers such as "(1)" link to the note list at the end of the document
    for a in soup.find_all("a", id=re.compile(r"^ntc")):
        a.decompose()


def parse_eurlex(act: str, html: str) -> list[Unit]:
    """Return recitals first, then articles, each in document order."""
    # The Publications Office serves XHTML; the HTML parser handles it and keeps ids intact.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    _strip_notes(soup)
    units: list[Unit] = []

    rcts = soup.find_all("div", id=re.compile(r"^rct_\d+$"))
    for d in rcts:
        number = d["id"].split("_")[1]
        lines = _lines(d)
        if lines:
            lines[0] = re.sub(rf"^\({number}\)\s*", "", lines[0])
        units.append(
            Unit(act, "recital", number, "", None, "\n".join(x for x in lines if x), d["id"])
        )

    for art in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        number = art["id"].split("_")[1]
        title_el = art.find("div", class_="eli-title")
        title = _clean(title_el.get_text(" ")) if title_el else ""
        loose: list[str] = []
        para_units: list[Unit] = []
        for ch in art.find_all(recursive=False):
            if ch is title_el or "oj-ti-art" in (ch.get("class") or []):
                continue
            if ch.name == "div" and _PARA_ID.match(ch.get("id", "")):
                pnum = str(int(ch["id"].split(".")[1]))
                lines = _lines(ch)
                if lines:
                    lines[0] = _LEAD_NUM.sub("", lines[0], count=1)
                para_units.append(
                    Unit(act, "article", number, title, pnum, "\n".join(lines), ch["id"])
                )
            elif ch.name == "p":
                t = _clean(ch.get_text(" "))
                if t:
                    loose.append(t)
            elif ch.name in ("table", "div"):
                wrapper = BeautifulSoup("<div></div>", "lxml").div
                wrapper.append(ch.__copy__())
                loose.extend(_lines(wrapper))
        if not para_units:
            if loose:
                units.append(Unit(act, "article", number, title, None, "\n".join(loose), art["id"]))
        else:
            if loose:  # text outside numbered paragraphs, kept as its own unit
                units.append(Unit(act, "article", number, title, None, "\n".join(loose), art["id"]))
            units.extend(para_units)
    return units
