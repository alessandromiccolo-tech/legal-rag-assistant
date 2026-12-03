"""Append-only JSONL audit log: one line per question."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(
        self,
        *,
        user: str,
        question: str,
        mode: str,
        retrieved: list[str],
        cited: list[str],
        latency_ms: dict[str, float],
        model: str | None,
        acl_drops: list[str],
        outcome: str,
        error: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "user": user,
            "question": question,
            "mode": mode,
            "retrieved_chunk_ids": retrieved,
            "cited_chunk_ids": cited,
            "latency_ms": {k: round(v, 1) for k, v in latency_ms.items()},
            "model": model,
            "acl_drops": acl_drops,
            "outcome": outcome,  # answered | not_found | error
            "error": error,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        return record
