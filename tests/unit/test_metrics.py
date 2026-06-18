from __future__ import annotations

import polars as pl

from src.evaluation.metrics import (
    ai_relevance_correlation,
    consistency,
    per_topic_precision_recall,
    topic_accuracy,
    topic_agreement,
)


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def test_topic_accuracy_basic():
    df = _frame([
        {"doc_id": "a", "primary_topic": "monetary_policy", "secondary_topics": ["fiscal_policy"], "jel_topic": "monetary_policy"},
        {"doc_id": "b", "primary_topic": "labor_markets", "secondary_topics": [], "jel_topic": "labor_markets"},
        {"doc_id": "c", "primary_topic": "trade", "secondary_topics": ["growth_productivity"], "jel_topic": "growth_productivity"},
    ])
    out = topic_accuracy(df)
    assert out["n_evaluated"] == 3
    assert out["accuracy_at_1"] == 2 / 3
    # @3 catches the third row via secondary_topics
    assert out["accuracy_at_3"] == 1.0


def test_topic_agreement_join():
    bl = _frame([
        {"doc_id": "a", "primary_topic": "x"},
        {"doc_id": "b", "primary_topic": "y"},
        {"doc_id": "c", "primary_topic": "z"},
    ])
    dp = _frame([
        {"doc_id": "a", "primary_topic": "x"},
        {"doc_id": "b", "primary_topic": "z"},
        {"doc_id": "c", "primary_topic": "z"},
    ])
    out = topic_agreement(bl, dp)
    assert out["n_compared"] == 3
    assert out["agreement_rate"] == 2 / 3


def test_ai_relevance_correlation_perfect():
    bl = _frame([
        {"doc_id": "a", "ai_relevance_score": 0.0},
        {"doc_id": "b", "ai_relevance_score": 0.5},
        {"doc_id": "c", "ai_relevance_score": 1.0},
    ])
    dp = _frame([
        {"doc_id": "a", "ai_relevance_score": 0.1},
        {"doc_id": "b", "ai_relevance_score": 0.6},
        {"doc_id": "c", "ai_relevance_score": 1.1},
    ])
    out = ai_relevance_correlation(bl, dp)
    assert out["n_compared"] == 3
    # Linear shift → r = 1
    assert abs(out["pearson_r"] - 1.0) < 1e-9


def test_consistency_categorical_stable():
    r1 = _frame([{"doc_id": "a", "primary_topic": "x"}, {"doc_id": "b", "primary_topic": "y"}])
    r2 = _frame([{"doc_id": "a", "primary_topic": "x"}, {"doc_id": "b", "primary_topic": "z"}])
    r3 = _frame([{"doc_id": "a", "primary_topic": "x"}, {"doc_id": "b", "primary_topic": "y"}])
    out = consistency([r1, r2, r3], "primary_topic")
    assert out["n_docs"] == 2
    assert out["stability_rate"] == 0.5  # only "a" stable across all three


def test_per_topic_precision_recall():
    df = _frame([
        {"doc_id": "1", "primary_topic": "A", "jel_topic": "A"},
        {"doc_id": "2", "primary_topic": "A", "jel_topic": "B"},
        {"doc_id": "3", "primary_topic": "B", "jel_topic": "B"},
        {"doc_id": "4", "primary_topic": "B", "jel_topic": "B"},
    ])
    rows = {r["topic"]: r for r in per_topic_precision_recall(df)}
    # A: tp=1 fp=1 fn=0 → precision=0.5, recall=1.0
    assert rows["A"]["precision"] == 0.5
    assert rows["A"]["recall"] == 1.0
    # B: tp=2 fp=0 fn=1 → precision=1.0, recall=2/3
    assert rows["B"]["precision"] == 1.0
    assert abs(rows["B"]["recall"] - 2 / 3) < 1e-9
