"""Parse the fictional law-firm memos: markdown with a small YAML front-matter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.S)


@dataclass(frozen=True)
class Memo:
    path: Path
    matter_id: str
    title: str
    author: str
    date: str
    body: str  # markdown without front-matter and without the fictional-demo banner


def parse_memo(path: Path) -> Memo:
    raw = path.read_text(encoding="utf-8")
    m = _FRONT.match(raw)
    if not m:
        raise ValueError(f"{path}: missing front-matter")
    meta = yaml.safe_load(m.group(1)) or {}
    missing = {"matter_id", "title", "author", "date"} - set(meta)
    if missing:
        raise ValueError(f"{path}: front-matter lacks {sorted(missing)}")
    body = "\n".join(
        ln for ln in m.group(2).splitlines() if not ln.lstrip().startswith("> **FICTIONAL")
    ).strip()
    return Memo(
        path=path,
        matter_id=str(meta["matter_id"]),
        title=str(meta["title"]),
        author=str(meta["author"]),
        date=str(meta["date"]),
        body=body,
    )


def parse_private_dir(root: Path) -> list[Memo]:
    return [parse_memo(p) for p in sorted(root.rglob("*.md"))]
