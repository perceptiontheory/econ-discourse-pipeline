from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from src.classification.schemas import ClassifiedDocument
from src.output.writer import ResultWriter, already_classified_ids


def _make_doc(doc_id: str) -> ClassifiedDocument:
    return ClassifiedDocument(
        doc_id=doc_id,
        doc_hash="h",
        engine="baseline",
        model="claude-sonnet-4-6",
        prompt_version="v1.0.0",
        taxonomy_version="v1.0.0",
        classified_at=datetime.now(UTC),
        classification_status="ok",
        primary_topic="monetary_policy",
        secondary_topics=[],
        topic_confidence=0.9,
        ai_relevance_score=0.0,
        ai_subtopics=[],
        tokens_used=100,
        cost_usd=0.001,
    )


def test_writer_consolidates_sidecar_into_parquet(tmp_path, monkeypatch):
    monkeypatch.setattr("src.output.writer.DATA_DIR", tmp_path)
    src = "nber"
    eng = "baseline"
    with ResultWriter(source=src, engine=eng) as w:
        w.append(_make_doc("a"))
        w.append(_make_doc("b"))
    parquet = tmp_path / "classified" / f"{src}_{eng}.parquet"
    assert parquet.exists()
    df = pl.read_parquet(parquet)
    assert set(df["doc_id"].to_list()) == {"a", "b"}


def test_writer_resumes_via_existing_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("src.output.writer.DATA_DIR", tmp_path)
    src = "nber"
    eng = "baseline"
    with ResultWriter(source=src, engine=eng) as w:
        w.append(_make_doc("a"))
    seen = already_classified_ids(src, eng)
    assert seen == {"a"}
    # Add another, the resume API still picks up "a"
    with ResultWriter(source=src, engine=eng) as w:
        w.append(_make_doc("b"))
    seen = already_classified_ids(src, eng)
    assert seen == {"a", "b"}
