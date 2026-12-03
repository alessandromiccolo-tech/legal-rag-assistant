from pathlib import Path

import pytest

from legal_rag.chunking import MAX_CHARS, build_corpus, chunks_from_unit, split_text
from legal_rag.parse_eurlex import Unit, parse_eurlex
from legal_rag.parse_private import parse_memo, parse_private_dir

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures"
RAW = ROOT / "data" / "raw"
PRIVATE = ROOT / "data" / "private"

needs_raw = pytest.mark.skipif(not (RAW / "GDPR.html").exists(), reason="run download_corpus.py")


@pytest.fixture(scope="module")
def mini() -> list[Unit]:
    return parse_eurlex("GDPR", (FIX / "MINI.html").read_text(encoding="utf-8"))


def test_mini_unit_counts(mini):
    assert [u.number for u in mini if u.unit_type == "recital"] == ["1", "2"]
    arts = [u for u in mini if u.unit_type == "article"]
    assert [(u.number, u.paragraph) for u in arts] == [("1", "1"), ("1", "2"), ("2", None)]


def test_recital_number_and_footnote_marker_removed(mini):
    r1 = mini[0]
    assert r1.text == "First recital text ."
    assert "(1)" not in r1.text


def test_paragraph_number_stripped_and_points_kept(mini):
    p2 = next(u for u in mini if u.number == "1" and u.paragraph == "2")
    assert p2.text.splitlines() == [
        "Controllers shall:",
        "(a) notify the authority within 72 hours;",
        "(b) keep records.",
    ]
    assert p2.anchor == "001.002"
    assert p2.source_url.endswith("CELEX:32016R0679#001.002")


def test_article_without_numbered_paragraphs_is_one_unit(mini):
    d = next(u for u in mini if u.unit_type == "article" and u.number == "2")
    assert d.title == "Definitions"
    assert d.text.startswith("For the purposes of this Regulation:")
    assert "(2) ‘beta’" in d.text


def test_chunk_metadata_and_prefix(mini):
    p2 = next(u for u in mini if u.number == "1" and u.paragraph == "2")
    (c,) = chunks_from_unit(p2)
    assert c.text.startswith(
        "General Data Protection Regulation (GDPR), Article 1(2) – Subject matter"
    )
    assert c.body == p2.text
    assert (c.act, c.unit_type, c.article, c.paragraph) == ("GDPR", "article", "1", "2")
    assert c.matter_id == "public"
    assert c.label == "GDPR Art. 1(2)"
    assert len(c.content_hash) == 16


def test_content_hash_changes_with_text(mini):
    u = mini[2]
    changed = Unit(**{**u.__dict__, "text": u.text + " changed"})
    assert chunks_from_unit(u)[0].content_hash != chunks_from_unit(changed)[0].content_hash


def test_split_text_respects_limit_and_keeps_everything():
    text = "\n".join(f"({i}) " + "word " * 40 for i in range(40))
    parts = split_text(text, 500)
    assert len(parts) > 1
    assert all(len(p) <= 500 for p in parts)
    assert "\n".join(parts) == text


def test_split_text_long_single_line_falls_back_to_sentences():
    text = ". ".join(f"sentence number {i} with filler words" for i in range(100))
    parts = split_text(text, 300)
    assert all(len(p) <= 300 for p in parts)


def test_memos_parse_and_have_matter_ids():
    memos = parse_private_dir(PRIVATE)
    assert len(memos) == 12
    assert {m.matter_id for m in memos} == {"MATTER-001", "MATTER-002", "MATTER-003"}
    for m in memos:
        assert m.title and m.author and m.date
        assert "FICTIONAL" not in m.body  # banner is stripped from indexed text
        assert "FICTIONAL" in m.path.read_text(encoding="utf-8")  # but present on disk


def test_memo_without_front_matter_is_rejected(tmp_path):
    bad = tmp_path / "x.md"
    bad.write_text("no front matter", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_memo(bad)


@needs_raw
@pytest.mark.slow
def test_gdpr_has_99_articles_and_173_recitals():
    units = parse_eurlex("GDPR", (RAW / "GDPR.html").read_text(encoding="utf-8"))
    assert len({u.number for u in units if u.unit_type == "article"}) == 99
    assert len([u for u in units if u.unit_type == "recital"]) == 173


@needs_raw
@pytest.mark.slow
def test_gdpr_art_17_1_text():
    units = parse_eurlex("GDPR", (RAW / "GDPR.html").read_text(encoding="utf-8"))
    u = next(x for x in units if x.number == "17" and x.paragraph == "1")
    assert u.title.startswith("Right to erasure")
    assert u.text.startswith("The data subject shall have the right to obtain from the controller")
    assert "(a) the personal data are no longer necessary" in u.text
    art33 = next(x for x in units if x.number == "33" and x.paragraph == "1")
    assert "not later than 72 hours" in art33.text


@needs_raw
@pytest.mark.slow
def test_full_corpus_builds_with_unique_ids_and_bounded_size():
    chunks = build_corpus(RAW, PRIVATE)
    assert len(chunks) > 2000
    assert all(len(c.body) <= MAX_CHARS + 50 or c.unit_type == "recital" for c in chunks)
    assert {c.matter_id for c in chunks} == {"public", "MATTER-001", "MATTER-002", "MATTER-003"}
    assert all(c.matter_id == "public" for c in chunks if c.unit_type != "memo")


def test_label_distinguishes_parts_of_a_split_unit():
    text = "\n".join(f"({i}) " + "w " * 300 for i in range(8))
    cs = chunks_from_unit(Unit("GDPR", "article", "9", "t", "1", text, "009.001"))
    assert len(cs) > 1
    assert [c.label for c in cs] == [f"GDPR Art. 9(1), part {i}" for i in range(1, len(cs) + 1)]
    assert len({c.chunk_id for c in cs}) == len(cs)
