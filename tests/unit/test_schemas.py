from __future__ import annotations

from datetime import UTC, date, datetime

from src.classification.schemas import ClassificationOutput, ClassifiedDocument
from src.ingestion.schemas import RawDocument


def test_raw_document_minimal():
    doc = RawDocument(
        doc_id="nber_w1",
        doc_hash="abc",
        source="nber",
        title="t",
        date=date(2024, 1, 1),
        raw_text="r",
        cleaned_text="c",
    )
    assert doc.authors == []
    assert doc.jel_codes is None


def test_classified_document_failed_record_has_no_topic():
    doc = ClassifiedDocument(
        doc_id="x",
        doc_hash="h",
        engine="baseline",
        model="claude-sonnet-4-6",
        prompt_version="v1.0.0",
        taxonomy_version="v1.0.0",
        classified_at=datetime.now(UTC),
        classification_status="parse_failed",
        error_message="boom",
        raw_response="{not json}",
    )
    assert doc.primary_topic is None
    assert doc.secondary_topics == []


def test_classification_output_validates_ranges():
    ClassificationOutput(
        primary_topic="monetary_policy",
        secondary_topics=["financial_stability"],
        topic_confidence=0.9,
        ai_relevance_score=0.0,
    )
