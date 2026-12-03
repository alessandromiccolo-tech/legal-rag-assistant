import json
import logging
import threading
from pathlib import Path

import pytest

from legal_rag.acl import NOT_FOUND, Acl, UnknownUserError
from legal_rag.audit import AuditLog
from legal_rag.embedding import FakeEmbedder
from legal_rag.index import build_index
from legal_rag.pipeline import retrieve_for_user
from legal_rag.retrieve import Retriever
from tests.test_retrieval import CHUNKS, mk

ROOT = Path(__file__).resolve().parent.parent
ACL_FILE = ROOT / "acl.yaml"
ALL_MODES = ["bm25", "dense", "hybrid"]
UNIVERSE = {"public", "MATTER-001", "MATTER-002", "MATTER-003"}


@pytest.fixture(scope="module")
def acl() -> Acl:
    return Acl.load(ACL_FILE)


def test_acl_defines_the_four_users(acl):
    assert set(acl.users) == {"partner_all", "assoc_acme", "assoc_nordbank", "public_user"}


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ("partner_all", {"public", "MATTER-001", "MATTER-002", "MATTER-003"}),
        ("assoc_acme", {"public", "MATTER-001"}),
        ("assoc_nordbank", {"public", "MATTER-002"}),
        ("public_user", {"public"}),
    ],
)
def test_matters_for(acl, user, expected):
    assert acl.matters_for(user, UNIVERSE) == expected


def test_grant_for_a_matter_not_in_the_index_is_ignored(acl):
    assert acl.matters_for("assoc_acme", {"public", "MATTER-002"}) == {"public"}


def test_unknown_user_is_rejected_and_cannot_see_anything(acl):
    with pytest.raises(UnknownUserError):
        acl.matters_for("mallory", UNIVERSE)
    assert not acl.can_see("mallory", "public")


@pytest.mark.parametrize("matter", [None, "", "MATTER-999"])
def test_can_see_fails_closed(acl, matter):
    assert not acl.can_see("assoc_acme", matter)
    assert not acl.can_see("public_user", matter)


def test_can_see_matrix(acl):
    assert acl.can_see("assoc_acme", "MATTER-001")
    assert not acl.can_see("assoc_acme", "MATTER-002")
    assert acl.can_see("partner_all", "MATTER-003")
    assert acl.can_see("public_user", "public")
    assert not acl.can_see("public_user", "MATTER-001")


def test_post_check_drops_and_warns(acl, caplog):
    chunks = [CHUNKS[0], CHUNKS[3], CHUNKS[4]]  # public, MATTER-001, MATTER-002
    with caplog.at_level(logging.WARNING, logger="legal_rag.acl"):
        kept, dropped = acl.post_check("assoc_acme", chunks)
    assert [c.chunk_id for c in kept] == ["a17", "m1"]
    assert [c.chunk_id for c in dropped] == ["m2"]
    assert any("m2" in r.message and "assoc_acme" in r.message for r in caplog.records)


# -- pipeline --------------------------------------------------------------------------------
@pytest.fixture()
def env(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path / "idx")
    return Retriever.open(tmp_path / "idx", emb), tmp_path


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("user", ["partner_all", "assoc_acme", "assoc_nordbank", "public_user"])
def test_no_user_ever_receives_a_chunk_outside_their_grant(env, acl, user, mode):
    retriever, _ = env
    for q in [
        "memo PickBot robot",
        "ransomware breach memo",
        "personal data breach",
        "Acme Nordbank",
    ]:
        res = retrieve_for_user(retriever, acl, user, q, mode, 10)
        for h in res.hits:
            assert acl.can_see(user, h.chunk.matter_id), (user, mode, q, h.chunk.chunk_id)
        assert res.acl_drops == []  # the first filter already did its job


class LeakyRetriever(Retriever):
    """A retriever whose filter is broken: it ignores the matter set entirely."""

    def search(self, query, mode="hybrid", k=10, matters=None):
        return super().search(query, mode, k, None)


def test_post_check_stops_a_broken_filter(env, acl, caplog):
    retriever, tmp = env
    leaky = LeakyRetriever(
        retriever.chunks, retriever.col, retriever.embedder, rrf_k=60, candidate_k=10
    )
    log = AuditLog(tmp / "audit.jsonl")
    with caplog.at_level(logging.WARNING, logger="legal_rag.acl"):
        res = retrieve_for_user(
            leaky, acl, "public_user", "Acme memo PickBot robot", "bm25", 10, audit=log
        )
    assert all(h.chunk.matter_id == "public" for h in res.hits)
    assert "m1" in res.acl_drops  # the restricted memo was retrieved, then dropped
    assert any("dropped chunk m1" in r.message for r in caplog.records)
    line = json.loads((tmp / "audit.jsonl").read_text().splitlines()[-1])
    assert "m1" in line["acl_drops"] and "m1" not in line["retrieved_chunk_ids"]


def test_not_found_message_is_identical_whatever_the_cause(env, acl):
    retriever, _ = env
    thresholds = {"bm25": 1e9}  # nothing can clear it
    restricted = retrieve_for_user(
        retriever, acl, "public_user", "PickBot Acme memo", "bm25", 5, thresholds
    )
    missing = retrieve_for_user(
        retriever, acl, "partner_all", "zzz nonexistent topic", "bm25", 5, thresholds
    )
    assert restricted.message == missing.message == NOT_FOUND
    assert restricted.hits == [] and missing.hits == []


def test_restricted_content_never_appears_in_what_the_user_gets(env, acl):
    retriever, _ = env
    res = retrieve_for_user(
        retriever, acl, "assoc_nordbank", "PickBot robot conformity Acme", "hybrid", 10
    )
    blob = " ".join(h.chunk.text + h.chunk.chunk_id + h.chunk.title for h in res.hits)
    assert "PickBot" not in blob and "Acme" not in blob


def test_unknown_user_raises_and_is_audited(env, acl):
    retriever, tmp = env
    log = AuditLog(tmp / "a.jsonl")
    with pytest.raises(UnknownUserError):
        retrieve_for_user(retriever, acl, "mallory", "anything", "bm25", 5, audit=log)
    line = json.loads((tmp / "a.jsonl").read_text().splitlines()[-1])
    assert line["outcome"] == "error" and line["user"] == "mallory"


# -- audit -----------------------------------------------------------------------------------
def test_audit_line_has_all_required_fields(env, acl):
    retriever, tmp = env
    log = AuditLog(tmp / "logs" / "audit.jsonl")
    retrieve_for_user(
        retriever, acl, "assoc_acme", "memo PickBot", "hybrid", 3, audit=log, model="m"
    )
    rec = json.loads((tmp / "logs" / "audit.jsonl").read_text().splitlines()[0])
    assert set(rec) == {
        "timestamp", "user", "question", "mode", "retrieved_chunk_ids", "cited_chunk_ids",
        "latency_ms", "model", "acl_drops", "outcome", "error",
    }  # fmt: skip
    assert rec["user"] == "assoc_acme" and rec["model"] == "m"
    assert {"acl_filter", "retrieve", "acl_post_check", "total"} <= set(rec["latency_ms"])
    assert rec["outcome"] == "answered"


def test_concurrent_requests_leak_nothing_and_audit_stays_valid(env, acl):
    retriever, tmp = env
    log = AuditLog(tmp / "audit.jsonl")
    users = ["partner_all", "assoc_acme", "assoc_nordbank", "public_user"]
    errors, leaks = [], []

    def work(i: int):
        user = users[i % 4]
        try:
            for q in ["memo PickBot robot", "ransomware breach memo", "personal data"]:
                res = retrieve_for_user(retriever, acl, user, q, "hybrid", 5, audit=log)
                leaks.extend(
                    h.chunk.chunk_id for h in res.hits if not acl.can_see(user, h.chunk.matter_id)
                )
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and leaks == []
    lines = (tmp / "audit.jsonl").read_text().splitlines()
    assert len(lines) == 36
    assert all(json.loads(x)["user"] in users for x in lines)


# -- full corpus (needs the real index; skipped in CI) ---------------------------------------
@pytest.mark.slow
def test_real_index_has_no_leaks_for_memo_questions(acl):
    from legal_rag.config import get_settings

    s = get_settings()
    if not (s.index_dir / "chunks.jsonl").exists():
        pytest.skip("no index built")
    from legal_rag.embedding import make_embedder

    retriever = Retriever.open(s.index_dir, make_embedder(s.embed_model))
    questions = [
        "How many customer records were affected by the Nordbank ransomware incident?",
        "What is the PickBot-7 safety function?",
        "What was StreamCo's average number of monthly active recipients?",
    ]
    for user in acl.users:
        for mode in ["bm25", "dense", "hybrid"]:
            for q in questions:
                res = retrieve_for_user(retriever, acl, user, q, mode, 10)
                assert res.acl_drops == []
                assert all(acl.can_see(user, h.chunk.matter_id) for h in res.hits)


def test_mk_helper_sanity():
    assert mk("x", "t", "MATTER-009").matter_id == "MATTER-009"
