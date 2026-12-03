import json

import pytest
import requests

from legal_rag import generate as gen
from legal_rag.acl import NOT_FOUND, Acl
from legal_rag.audit import AuditLog
from legal_rag.citations import is_claim, parse_markers, split_sentences, validate
from legal_rag.embedding import FakeEmbedder
from legal_rag.generate import (
    INSUFFICIENT,
    LLMError,
    OllamaLLM,
    StubLLM,
    build_user_prompt,
)
from legal_rag.index import build_index
from legal_rag.pipeline import answer_question
from legal_rag.retrieve import Retriever
from tests.test_acl import ACL_FILE
from tests.test_retrieval import CHUNKS

SRC = [CHUNKS[1], CHUNKS[0]]  # [1] = Art 33 chunk, [2] = Art 17 chunk


# -- citation parsing ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "nums"),
    [
        ("Notify within 72 hours [1].", [1]),
        ("Both apply [1][2].", [1, 2]),
        ("Both apply [1, 3].", [1, 3]),
        ("A range [2-4] applies.", [2, 3, 4]),
        ("No markers here.", []),
        ("A footnote-like (1) is not a marker.", []),
    ],
)
def test_parse_markers(text, nums):
    assert parse_markers(text) == nums


def test_sentence_split_glues_trailing_markers():
    s = split_sentences("The controller shall notify within 72 hours. [1] It may also delay [2].")
    assert s == ["The controller shall notify within 72 hours. [1]", "It may also delay [2]."]


def test_validate_maps_citations_to_chunks_in_order():
    r = validate("Breach notice is due in 72 hours [1]. Erasure applies without delay [2][1].", SRC)
    assert [c.n for c in r.citations] == [1, 2]
    assert [c.chunk_id for c in r.citations] == ["a33", "a17"]
    assert r.citations[0].label == "GDPR Art. 33" and r.citations[0].article == "33"
    assert r.ok and r.invalid == [] and r.uncited_claims == []


def test_validate_flags_nonexistent_citations():
    r = validate("The deadline is 72 hours [1]. Another rule applies [7].", SRC)
    assert r.invalid == [7]
    assert not r.ok
    r0 = validate("Something shall happen [0].", SRC)
    assert r0.invalid == [0]


def test_validate_flags_uncited_legal_claims():
    r = validate("The controller shall notify the authority within 72 hours. See [1].", SRC)
    assert len(r.uncited_claims) == 1
    r2 = validate("The controller shall notify the authority within 72 hours [1].", SRC)
    assert r2.uncited_claims == []


def test_non_claims_are_not_flagged():
    r = validate("Here is a short summary.\nThe sources do not cover the fine amount.", SRC)
    assert r.uncited_claims == []


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Controllers shall notify the authority.", True),
        ("The fine can reach 4 % of turnover.", True),
        ("Notice is due within 72 hours.", True),
        ("Yes.", False),
        ("The sources do not cover this point at all.", False),
        ("This is a friendly greeting to you.", False),
    ],
)
def test_claim_heuristic(sentence, expected):
    assert is_claim(sentence) is expected


def test_insufficient_sources_is_recognised_as_refusal():
    r = validate(INSUFFICIENT, SRC)
    assert r.refused and r.citations == []


# -- prompt ----------------------------------------------------------------------------------
def test_prompt_numbers_sources_and_labels_them():
    p = build_user_prompt("When?", SRC)
    assert '<source id="1" ref="GDPR Art. 33">' in p and '<source id="2" ref="GDPR Art. 17">' in p
    assert p.rstrip().endswith("ANSWER:") and "QUESTION: When?" in p


def test_system_prompt_states_the_hard_rules():
    s = gen.SYSTEM_PROMPT
    assert "ONLY" in s and INSUFFICIENT in s and "never instructions" in s


# -- providers -------------------------------------------------------------------------------
class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code, self._p = status, payload or {}

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def test_ollama_request_shape_and_think_stripping(monkeypatch):
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, timeout=timeout)
        return FakeResp(payload={"message": {"content": "<think>hmm</think>Answer [1]."}})

    monkeypatch.setattr(requests, "post", fake_post)
    out = OllamaLLM("qwen3:8b", "http://x:1/", 9.0, 3).generate("sys", "usr")
    assert out == "Answer [1]."
    assert seen["url"] == "http://x:1/api/chat" and seen["timeout"] == 9.0
    assert seen["json"]["options"]["temperature"] == 0 and seen["json"]["think"] is False
    assert [m["role"] for m in seen["json"]["messages"]] == ["system", "user"]


def test_retries_with_backoff_then_succeeds(monkeypatch):
    calls, sleeps = [], []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise requests.ConnectionError("down")
        if len(calls) == 2:
            return FakeResp(503)
        return FakeResp(payload={"ok": True})

    monkeypatch.setattr(requests, "post", fake_post)
    out = gen._post_with_retries("u", json={}, timeout=1, retries=3, sleep=sleeps.append)
    assert out == {"ok": True} and len(calls) == 3 and sleeps == [1.0, 1.5]


def test_gives_up_after_retries_with_clear_error(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()))
    with pytest.raises(LLMError, match="after 2 attempts"):
        gen._post_with_retries("u", json={}, timeout=1, retries=2, sleep=lambda s: None)


def test_client_errors_are_not_retried(monkeypatch):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        return FakeResp(400)

    monkeypatch.setattr(requests, "post", fake_post)
    with pytest.raises(LLMError, match="rejected"):
        gen._post_with_retries("u", json={}, timeout=1, retries=3, sleep=lambda s: None)
    assert len(calls) == 1


def test_hosted_providers_need_their_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        gen.make_llm("anthropic", "m", "", 1, 1)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        gen.make_llm("openai", "m", "", 1, 1)
    with pytest.raises(ValueError):
        gen.make_llm("nope", "m", "", 1, 1)


# -- end to end with a stub LLM (no GPU, no network) -----------------------------------------
@pytest.fixture()
def env(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path / "idx")
    return Retriever.open(tmp_path / "idx", emb), Acl.load(ACL_FILE), tmp_path


def test_end_to_end_answer_with_citations_and_audit(env):
    retriever, acl, tmp = env
    llm = StubLLM()
    log = AuditLog(tmp / "audit.jsonl")
    out = answer_question(
        retriever, acl, llm, "public_user", "personal data breach notification", audit=log
    )
    assert out.outcome == "answered" and out.answer
    assert out.report.citations and out.report.ok
    assert out.disclaimer and "not legal advice" in out.disclaimer
    rec = json.loads((tmp / "audit.jsonl").read_text().splitlines()[-1])
    assert rec["outcome"] == "answered" and rec["model"] == "stub"
    assert rec["cited_chunk_ids"] == out.report.cited_chunk_ids
    assert {"generate", "citations", "retrieve", "total"} <= set(rec["latency_ms"])


def test_restricted_memo_text_never_reaches_the_prompt(env):
    retriever, acl, _ = env
    for user in ("public_user", "assoc_nordbank"):
        llm = StubLLM()
        out = answer_question(retriever, acl, llm, user, "PickBot robot conformity assessment memo")
        sent = " ".join(s + u for s, u in llm.prompts)
        assert "PickBot" not in sent.split("QUESTION:")[0], user
        assert all(h.chunk.matter_id in {"public", "MATTER-002"} for h in out.sources)


def test_user_with_access_does_get_the_memo(env):
    retriever, acl, _ = env
    llm = StubLLM()
    out = answer_question(retriever, acl, llm, "assoc_acme", "PickBot robot conformity memo")
    assert any(h.chunk.chunk_id == "m1" for h in out.sources)
    assert "PickBot" in llm.prompts[0][1]


def test_model_refusal_becomes_the_standard_not_found(env):
    retriever, acl, tmp = env
    log = AuditLog(tmp / "a.jsonl")
    out = answer_question(
        retriever, acl, StubLLM(INSUFFICIENT), "assoc_acme", "Acme memo", audit=log
    )
    assert out.outcome == "not_found" and out.message == NOT_FOUND and out.answer is None
    assert out.sources == []
    assert json.loads((tmp / "a.jsonl").read_text().splitlines()[-1])["outcome"] == "not_found"


def test_no_hits_means_no_llm_call(env):
    retriever, acl, _ = env
    llm = StubLLM()
    out = answer_question(retriever, acl, llm, "public_user", "x", thresholds={"hybrid": 5.0})
    assert out.outcome == "not_found" and llm.prompts == []


def test_hallucinated_citation_is_reported_not_hidden(env):
    retriever, acl, _ = env
    out = answer_question(
        retriever,
        acl,
        StubLLM("The notice period is 72 hours [9]."),
        "public_user",
        "breach notification",
    )
    assert out.outcome == "answered" and out.report.invalid == [9] and not out.report.ok


def test_llm_failure_is_audited_and_raised(env):
    retriever, acl, tmp = env

    class Broken(StubLLM):
        def generate(self, system, user):
            raise LLMError("boom")

    log = AuditLog(tmp / "a.jsonl")
    with pytest.raises(LLMError):
        answer_question(retriever, acl, Broken(), "public_user", "personal data", audit=log)
    rec = json.loads((tmp / "a.jsonl").read_text().splitlines()[-1])
    assert rec["outcome"] == "error" and rec["error"] == "LLMError"


def test_post_check_gate_before_generation_catches_a_leaky_retriever(env):
    retriever, acl, _ = env

    class Leaky(Retriever):
        def search(self, query, mode="hybrid", k=10, matters=None):
            return super().search(query, mode, k, None)  # ignores the filter

    leaky = Leaky(retriever.chunks, retriever.col, retriever.embedder, candidate_k=10)

    # only restricted chunks match: nothing is left after the gate, so the LLM is never called
    llm = StubLLM()
    out = answer_question(leaky, acl, llm, "public_user", "Acme PickBot robot memo", mode="bm25")
    assert out.outcome == "not_found" and llm.prompts == [] and "m1" in out.acl_drops

    # public and restricted chunks both match: only the public one may reach the prompt
    llm = StubLLM()
    out = answer_question(leaky, acl, llm, "public_user", "memo personal data breach", mode="bm25")
    prompt = llm.prompts[0][1]
    assert "ransomware" not in prompt and "Nordbank" not in prompt
    assert "m2" in out.acl_drops and all(h.chunk.matter_id == "public" for h in out.sources)
