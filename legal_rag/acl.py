"""Users, matters and ethical walls.

Two independent mechanisms use this module:
  1. `matters_for` builds the set that retrieval filters on (Chroma `where`, BM25 pre-filter);
  2. `post_check` re-verifies every chunk right before generation, using `can_see`, which does
     not share code with (1). If the first ever fails, the second still stops the leak.
Everything fails closed: unknown user, unknown matter or missing matter id means "no access".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from legal_rag.chunking import PUBLIC, Chunk

log = logging.getLogger("legal_rag.acl")

NOT_FOUND = "Not found in the documents you can access."


class UnknownUserError(Exception):
    pass


@dataclass(frozen=True)
class User:
    user_id: str
    description: str
    matters: frozenset[str]  # may contain "*"

    @property
    def sees_all(self) -> bool:
        return "*" in self.matters


class Acl:
    def __init__(self, users: dict[str, User]) -> None:
        self.users = users

    @classmethod
    def load(cls, path: Path) -> Acl:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        users = {}
        for uid, spec in (data.get("users") or {}).items():
            matters = frozenset(str(m) for m in (spec or {}).get("matters") or [])
            users[uid] = User(uid, (spec or {}).get("description", ""), matters)
        if not users:
            raise ValueError(f"{path}: no users defined")
        return cls(users)

    def user(self, user_id: str) -> User:
        try:
            return self.users[user_id]
        except KeyError:
            raise UnknownUserError(user_id) from None

    # -- (1) filter set used inside retrieval -------------------------------------------------
    def matters_for(self, user_id: str, universe: set[str]) -> frozenset[str]:
        """Matter ids the user may search. `universe` = matter ids present in the index."""
        u = self.user(user_id)
        granted = set(universe) if u.sees_all else (set(u.matters) & set(universe))
        return frozenset(granted | {PUBLIC})

    # -- (2) independent per-chunk check ------------------------------------------------------
    def can_see(self, user_id: str, matter_id: str | None) -> bool:
        try:
            u = self.user(user_id)
        except UnknownUserError:
            return False
        if not matter_id:
            return False  # fail closed
        if matter_id == PUBLIC:
            return True
        return u.sees_all or matter_id in u.matters

    def post_check(self, user_id: str, chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
        """Split chunks into (allowed, dropped). Every drop is logged as a warning."""
        kept, dropped = [], []
        for c in chunks:
            (kept if self.can_see(user_id, c.matter_id) else dropped).append(c)
        for c in dropped:
            log.warning(
                "ACL post-check dropped chunk %s (matter %s) for user %s: retrieval filter let "
                "it through",
                c.chunk_id,
                c.matter_id,
                user_id,
            )
        return kept, dropped
