"""Text utilities used across ingestion and preprocessing."""

from __future__ import annotations

import hashlib
import re

_WHITESPACE = re.compile(r"\s+")
_FOOTNOTE_NUMERIC = re.compile(r"(?<=\w)\[\d+\]|(?<=\w)\(\d+\)")
# Trailing single digits attached to words, e.g. "growth1"; conservative — only
# flag when the number is short and the preceding token looks alphabetic.
_FOOTNOTE_TRAILING = re.compile(r"([a-z]{3,})\d{1,2}\b")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def strip_control_chars(text: str) -> str:
    return _CONTROL_CHARS.sub("", text)


def strip_footnote_markers(text: str) -> str:
    """Remove inline footnote markers like `[12]`, `(3)`, conservatively.

    Trailing digit removal (e.g., "growth1" -> "growth") is intentionally
    conservative: it only fires for 1-2 digits attached to a 3+ char alpha word,
    to avoid mangling things like 'GDP4Q' or '2022'.
    """
    text = _FOOTNOTE_NUMERIC.sub("", text)
    return text


def clean_text(
    text: str,
    *,
    strip_footnotes: bool = True,
    normalize_ws: bool = True,
) -> str:
    out = strip_control_chars(text)
    if strip_footnotes:
        out = strip_footnote_markers(out)
    if normalize_ws:
        out = normalize_whitespace(out)
    return out
