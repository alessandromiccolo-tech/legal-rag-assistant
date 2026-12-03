import pytest

from legal_rag.chunking import Chunk, _hash
from legal_rag.embedding import FakeEmbedder, FakeReranker
from legal_rag.index import build_index
from legal_rag.retrieve import Hit, Retriever, apply_threshold, relevance_of, rrf
from legal_rag.tokenizer import tokenize


def mk(cid: str, text: str, matter: str = "public", article: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=cid,
        text=text,
        body=text,
        doc_id=cid,
        act="GDPR",
        unit_type="article",
        article=article,
        paragraph=None,
        title="t",
        source_url="u",
        matter_id=matter,
        content_hash=_hash(cid, text),
    )


CHUNKS = [
    mk("a17", "Article 17 right to erasure of personal data without undue delay", article="17"),
    mk("a33", "Article 33 notification of a personal data breach within 72 hours", article="33"),
    mk("a5", "Article 5 principles relating to processing of personal data", article="5"),
    mk("m1", "Acme memo about the PickBot robot conformity assessment", "MATTER-001"),
    mk("m2", "Nordbank memo about the ransomware breach notification", "MATTER-002"),
]


# -- tokenizer -------------------------------------------------------------------------------
def test_tokenizer_keeps_article_references():
    t = tokenize("Under Article 17(1)(a) of the Regulation")
    assert {"art17", "art17(1)", "17(1)", "17(1)(a)", "regulation"} <= set(t)
    assert "the" not in t and "of" not in t


def test_tokenizer_abbreviation_and_bare_reference():
    assert "art33" in tokenize("see Art. 33")
    assert "33(1)" in tokenize("pursuant to 33(1) above")


def test_header_and_query_forms_meet():
    chunk_tokens = set(tokenize("General Data Protection Regulation (GDPR), Article 17(1) – Right"))
    query_tokens = set(tokenize("what does article 17 say"))
    assert "art17" in chunk_tokens & query_tokens


# -- RRF -------------------------------------------------------------------------------------
def test_rrf_maths():
    s = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    assert s["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["c"] == pytest.approx(1 / 63)


def test_rrf_rewards_agreement_over_single_high_rank():
    s = rrf([["x", "y"], ["z", "y"]], k=60)
    assert max(s, key=s.get) == "y"  # ranked 2nd by both beats 1st by one only


# -- threshold -------------------------------------------------------------------------------
def test_threshold_disabled_keeps_all_and_enabled_filters():
    hits = [Hit(CHUNKS[0], 0.9, dense_score=0.9), Hit(CHUNKS[1], 0.2, dense_score=0.2)]
    assert apply_threshold(hits, "dense", {}) == hits
    kept = apply_threshold(hits, "dense", {"dense": 0.5})
    assert [h.chunk.chunk_id for h in kept] == ["a17"]
    assert apply_threshold(hits, "dense", {"dense": 0.99}) == []


def test_threshold_uses_mode_specific_score():
    h = Hit(CHUNKS[0], 1.0, bm25_score=7.0, dense_score=0.3, rerank_score=-2.0)
    assert relevance_of(h, "bm25") == 7.0
    assert relevance_of(h, "hybrid") == 0.3
    assert relevance_of(h, "hybrid_rerank") == -2.0


# -- retriever with fake embedder ------------------------------------------------------------
@pytest.fixture()
def retriever(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path)
    return Retriever.open(tmp_path, emb, reranker=FakeReranker(), candidate_k=10, rerank_top=5)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_every_mode_finds_the_erasure_article(retriever, mode):
    hits = retriever.search("right to erasure personal data", mode, 3, frozenset({"public"}))
    assert hits[0].chunk.chunk_id == "a17"


def test_bm25_article_reference_query(retriever):
    hits = retriever.search("article 33", "bm25", 3, frozenset({"public"}))
    assert hits[0].chunk.chunk_id == "a33"


def test_matter_filter_applies_to_every_mode(retriever):
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = retriever.search("memo breach robot", mode, 10, frozenset({"public"}))
        assert all(h.chunk.matter_id == "public" for h in hits), mode
    hits = retriever.search("memo ransomware", "hybrid", 10, frozenset({"public", "MATTER-002"}))
    assert hits[0].chunk.chunk_id == "m2"
    assert all(h.chunk.matter_id in {"public", "MATTER-002"} for h in hits)


def test_empty_matter_set_returns_nothing(retriever):
    for mode in ("bm25", "dense", "hybrid"):
        assert retriever.search("breach", mode, 5, frozenset()) == []


def test_hybrid_hits_carry_all_scores(retriever):
    hits = retriever.search("personal data breach notification", "hybrid", 5, frozenset({"public"}))
    assert all(h.dense_score is not None for h in hits)  # even BM25-only hits get a cosine
    assert hits[0].score >= hits[-1].score


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", "magic", 3)


def test_bm25_uses_only_allowed_documents_for_statistics(retriever):
    allowed = retriever._bm25_for(frozenset({"public"}))[1]
    assert {c.matter_id for c in allowed} == {"public"}


# -- incremental indexing --------------------------------------------------------------------
def test_second_ingest_embeds_nothing(tmp_path):
    emb = FakeEmbedder()
    s1 = build_index(CHUNKS, emb, tmp_path)
    assert (s1.added, s1.embedded) == (len(CHUNKS), len(CHUNKS))
    emb.calls.clear()
    s2 = build_index(CHUNKS, emb, tmp_path)
    assert (s2.added, s2.updated, s2.removed, s2.unchanged) == (0, 0, 0, len(CHUNKS))
    assert emb.calls == []


def test_changed_chunk_reembeds_only_that_chunk(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path)
    emb.calls.clear()
    edited = [
        mk("a33", "Article 33 notification within 96 hours", article="33")
        if c.chunk_id == "a33"
        else c
        for c in CHUNKS
    ]
    s = build_index(edited, emb, tmp_path)
    assert (s.added, s.updated, s.removed, s.unchanged) == (0, 1, 0, len(CHUNKS) - 1)
    assert emb.calls == [1]
    r = Retriever.open(tmp_path, emb)
    assert "96" in r.by_id["a33"].text


def test_removed_chunk_is_dropped_from_dense_and_bm25(tmp_path):
    emb = FakeEmbedder()
    build_index(CHUNKS, emb, tmp_path)
    s = build_index([c for c in CHUNKS if c.chunk_id != "m1"], emb, tmp_path)
    assert s.removed == 1
    r = Retriever.open(tmp_path, emb)
    for mode in ("bm25", "dense"):
        ids = [h.chunk.chunk_id for h in r.search("PickBot robot", mode, 10, None)]
        assert "m1" not in ids


def test_index_refuses_a_different_embedder(tmp_path):
    build_index(CHUNKS, FakeEmbedder(), tmp_path)

    class Other(FakeEmbedder):
        name = "other"

    with pytest.raises(RuntimeError, match="embedder"):
        build_index(CHUNKS, Other(), tmp_path)
