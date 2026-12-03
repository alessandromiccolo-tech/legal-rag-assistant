"""Pure helpers for the Streamlit app, kept apart so they can be unit tested without a browser."""

from __future__ import annotations

import re

_MARKER = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")

# Pipeline stages shown to the user, in order. acl_post_check is shown as part of the filter.
STAGES = [
    ("acl_filter", "Access filter"),
    ("retrieve", "Retrieval"),
    ("threshold", "Threshold"),
    ("acl_post_check", "Access re-check"),
    ("generate", "Generation (LLM)"),
    ("citations", "Citation check"),
]

MODE_LABELS = {
    "bm25": "BM25 (keywords)",
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + rerank",
}


def style_markers(answer: str) -> str:
    """Turn `[2]` into a bold, code-styled chip so citations stand out in the answer text."""
    return _MARKER.sub(lambda m: f"**`[{m.group(1)}]`**", answer)


def latency_rows(latency_ms: dict[str, float]) -> list[tuple[str, float]]:
    """(label, ms) for the stages that actually ran, then the total."""
    rows = [(label, latency_ms[key]) for key, label in STAGES if key in latency_ms]
    if "total" in latency_ms:
        rows.append(("Total", latency_ms["total"]))
    return rows


def source_location(url: str) -> tuple[str, bool]:
    """(text, is_web_link). Memos are local files, so they are shown as a path, not a link."""
    return url, url.startswith("http")
