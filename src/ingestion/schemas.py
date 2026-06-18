"""Schemas for raw documents flowing out of source adapters and preprocessing."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class RawDocument(BaseModel):
    """Normalized document, post-ingestion and post-preprocessing.

    `raw_text` and `cleaned_text` are both preserved per §4.1 — cleaning never
    destroys source fidelity. `doc_hash` is sha256(cleaned_text) and is the
    stable identity used in the result cache key.
    """

    model_config = ConfigDict(frozen=False)

    doc_id: str
    doc_hash: str
    source: str  # "nber" | "bis"
    title: str
    authors: list[str] = Field(default_factory=list)
    institution_raw: str | None = None
    institution_normalized: str | None = None
    date: date
    raw_text: str
    cleaned_text: str
    jel_codes: list[str] | None = None  # NBER only
    url: str | None = None
