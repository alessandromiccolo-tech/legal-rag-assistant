"""Turn parsed units and memos into retrieval chunks with full metadata."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from legal_rag.acts import ACTS
from legal_rag.parse_eurlex import Unit, parse_eurlex
from legal_rag.parse_private import Memo, parse_private_dir

MAX_CHARS = 1800  # above this a unit is split at list-item / sentence boundaries
PUBLIC = "public"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str  # what gets embedded and indexed: context prefix + body
    body: str  # the legal text alone, shown to the user and sent to the LLM
    doc_id: str
    act: str  # act short name, or "MEMO" for private memos
    unit_type: str  # article | recital | memo
    article: str | None
    paragraph: str | None
    title: str
    source_url: str
    matter_id: str  # "public" for EU law
    content_hash: str

    def metadata(self) -> dict:
        d = asdict(self)
        d.pop("text")
        d.pop("body")
        return {k: ("" if v is None else v) for k, v in d.items()}

    @property
    def part(self) -> int | None:
        """1-based part number when a long unit was split, else None."""
        tail = self.chunk_id.rsplit(":", 1)[-1]
        return int(tail) + 1 if tail.isdigit() and self.chunk_id.count(":") > 1 else None

    @property
    def label(self) -> str:
        """Human-readable reference such as 'GDPR Art. 17(1)' (with ', part 2' if split)."""
        part = f", part {self.part}" if self.part else ""
        if self.unit_type == "recital":
            return f"{self.act} Recital {self.article}{part}"
        if self.unit_type == "memo":
            return f"{self.matter_id} memo: {self.title}{part}"
        p = f"({self.paragraph})" if self.paragraph else ""
        return f"{self.act} Art. {self.article}{p}{part}"


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on line boundaries (list items), falling back to sentences for very long lines."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            pieces.append(line)
        else:
            pieces.extend(s for s in re.split(r"(?<=[.;:])\s+", line) if s)
    parts: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > max_chars:
            parts.append(cur)
            cur = piece
        else:
            cur = f"{cur}\n{piece}" if cur else piece
    if cur:
        parts.append(cur)
    return parts


def chunks_from_unit(u: Unit) -> list[Chunk]:
    act = ACTS[u.act]
    if u.unit_type == "recital":
        header = f"{act.name} ({act.short}), Recital {u.number}"
        ref = f"rec{u.number}"
    else:
        p = f"({u.paragraph})" if u.paragraph else ""
        header = f"{act.name} ({act.short}), Article {u.number}{p}"
        if u.title:
            header += f" – {u.title}"
        ref = f"art{u.number}" + (f"p{u.paragraph}" if u.paragraph else "")
    parts = split_text(u.text)
    out = []
    for i, body in enumerate(parts):
        suffix = f" [part {i + 1}/{len(parts)}]" if len(parts) > 1 else ""
        text = f"{header}{suffix}\n{body}"
        cid = f"{u.act}:{ref}" + (f":{i}" if len(parts) > 1 else "")
        out.append(
            Chunk(
                chunk_id=cid,
                text=text,
                body=body,
                doc_id=u.act,
                act=u.act,
                unit_type=u.unit_type,
                article=u.number,
                paragraph=u.paragraph,
                title=u.title,
                source_url=u.source_url,
                matter_id=PUBLIC,
                content_hash=_hash(cid, text),
            )
        )
    return out


def chunks_from_memo(m: Memo, root: Path) -> list[Chunk]:
    rel = m.path.relative_to(root).with_suffix("").as_posix()
    doc_id = f"{m.matter_id}/{m.path.stem}"
    header = f"{m.matter_id} memo – {m.title} ({m.author}, {m.date})"
    parts = split_text(m.body)
    out = []
    for i, body in enumerate(parts):
        suffix = f" [part {i + 1}/{len(parts)}]" if len(parts) > 1 else ""
        text = f"{header}{suffix}\n{body}"
        cid = f"MEMO:{doc_id}" + (f":{i}" if len(parts) > 1 else "")
        out.append(
            Chunk(
                chunk_id=cid,
                text=text,
                body=body,
                doc_id=doc_id,
                act="MEMO",
                unit_type="memo",
                article=None,
                paragraph=None,
                title=m.title,
                source_url=f"data/private/{rel}.md",
                matter_id=m.matter_id,
                content_hash=_hash(cid, text),
            )
        )
    return out


def build_corpus(raw_dir: Path, private_dir: Path, acts: list[str] | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for short in acts or list(ACTS):
        html = (raw_dir / f"{short}.html").read_text(encoding="utf-8")
        for unit in parse_eurlex(short, html):
            chunks.extend(chunks_from_unit(unit))
    for memo in parse_private_dir(private_dir):
        chunks.extend(chunks_from_memo(memo, private_dir))
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        dup = {i for i in ids if ids.count(i) > 1}
        raise ValueError(f"duplicate chunk ids: {sorted(dup)[:5]}")
    return chunks
