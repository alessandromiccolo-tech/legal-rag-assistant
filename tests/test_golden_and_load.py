from pathlib import Path

import pytest

from eval.golden import MINIMUM, load_golden, verify
from eval.load_test import run_load
from legal_rag.acl import Acl
from legal_rag.audit import AuditLog
from legal_rag.chunking import build_corpus
from legal_rag.embedding import FakeEmbedder
from legal_rag.generate import StubLLM
from legal_rag.index import build_index
from legal_rag.retrieve import Retriever
from tests.test_acl import ACL_FILE
from tests.test_retrieval import CHUNKS

ROOT = Path(__file__).resolve().parent.parent


def test_golden_set_has_the_required_shape():
    items = load_golden()
    assert len(items) >= 60
    by_type = {t: [i for i in items if i["type"] == t] for t in MINIMUM}
    assert all(len(by_type[t]) >= n for t, n in MINIMUM.items())
    assert len({i["id"] for i in items}) == len(items)
    assert all(not i["expected"] for i in by_type["unanswerable"])
    assert all(
        i["expected"] and i["reference"] and i["evidence"]
        for t in ("single", "multi", "acl")
        for i in by_type[t]
    )
    assert all(i["allowed_users"] for i in by_type["acl"])


def test_acl_questions_include_a_matter_no_associate_can_see():
    # MATTER-003 has no associate: only the partner may get answers about StreamCo
    a09 = next(i for i in load_golden() if i["id"] == "A09")
    assert a09["allowed_users"] == ["partner_all"]


@pytest.mark.slow
@pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "GDPR.html").exists(), reason="corpus not downloaded"
)
def test_every_golden_answer_is_in_the_text_it_points_to():
    chunks = build_corpus(ROOT / "data" / "raw", ROOT / "data" / "private")
    assert verify(load_golden(), chunks) == []


def test_load_run_with_stub_llm_has_no_leaks_or_errors(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path / "idx")
    retriever = Retriever.open(tmp_path / "idx", emb)
    stats = run_load(
        retriever,
        Acl.load(ACL_FILE),
        StubLLM(),
        load_golden(),
        AuditLog(tmp_path / "a.jsonl"),
        n_users=10,
    )
    assert stats["errors"] == [] and stats["leaks"] == []
    assert stats["completed"] == stats["requests"] == 100
    assert len((tmp_path / "a.jsonl").read_text().splitlines()) == 100
