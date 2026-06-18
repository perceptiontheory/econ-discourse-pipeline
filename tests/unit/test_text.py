from __future__ import annotations

from src.utils.text import clean_text, doc_hash, normalize_whitespace, strip_footnote_markers


def test_normalize_whitespace_collapses_and_trims():
    assert normalize_whitespace("  a   b\n\nc\t\td  ") == "a b c d"


def test_strip_footnote_markers_removes_inline_brackets():
    assert strip_footnote_markers("growth[12] is robust") == "growth is robust"
    assert strip_footnote_markers("see Smith(3) on this") == "see Smith on this"


def test_clean_text_preserves_numeric_tokens():
    out = clean_text("In 2022, GDP grew by 4.2%.")
    assert "2022" in out
    assert "4.2" in out


def test_doc_hash_is_stable():
    assert doc_hash("hello world") == doc_hash("hello world")
    assert doc_hash("a") != doc_hash("b")
    assert len(doc_hash("a")) == 64
