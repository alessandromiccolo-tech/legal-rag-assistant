from app.view import latency_rows, source_location, style_markers


def test_markers_become_chips_and_text_is_kept():
    out = style_markers("Notify within 72 hours [1]. See also [2, 3].")
    assert "**`[1]`**" in out and "**`[2, 3]`**" in out
    assert out.startswith("Notify within 72 hours")


def test_latency_rows_skip_stages_that_did_not_run():
    rows = latency_rows({"retrieve": 5.0, "acl_filter": 0.1, "total": 6.0})
    assert [r[0] for r in rows] == ["Access filter", "Retrieval", "Total"]


def test_memo_paths_are_not_links():
    assert source_location("https://eur-lex.europa.eu/x")[1] is True
    assert source_location("data/private/m/01.md")[1] is False
