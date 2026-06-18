"""Schemas for classified documents (engine output)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ClassificationStatus = Literal["ok", "parse_failed", "api_error", "schema_invalid"]
AIFraming = Literal["opportunity", "risk", "neutral", "mixed"]


class ClassifiedDocument(BaseModel):
    """Output schema (§4.2). Failed docs are retained with status != 'ok'."""

    model_config = ConfigDict(frozen=False)

    # === Reference ===
    doc_id: str
    doc_hash: str
    engine: str  # "baseline" | "dspy"
    model: str
    prompt_version: str
    taxonomy_version: str
    classified_at: datetime

    # === Status ===
    classification_status: ClassificationStatus
    error_message: str | None = None
    raw_response: str | None = None

    # === Topic Classification ===
    primary_topic: str | None = None
    secondary_topics: list[str] = Field(default_factory=list)
    topic_confidence: float | None = None  # 0.0–1.0; self-reported (weak signal)

    # === AI Relevance ===
    ai_relevance_score: float | None = None  # 0.0–1.0
    ai_framing: AIFraming | None = None
    ai_subtopics: list[str] = Field(default_factory=list)

    # === Pipeline Metadata ===
    tokens_used: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0


class ClassificationOutput(BaseModel):
    """The shape an engine should produce from a single LLM call (pre-status,
    pre-metadata). Used to validate parsed JSON before composing into a
    `ClassifiedDocument`.
    """

    primary_topic: str
    secondary_topics: list[str] = Field(default_factory=list, max_length=3)
    topic_confidence: float = Field(ge=0.0, le=1.0)
    ai_relevance_score: float = Field(ge=0.0, le=1.0)
    ai_framing: AIFraming | None = None
    ai_subtopics: list[str] = Field(default_factory=list)
