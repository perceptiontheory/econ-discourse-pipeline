"""Evaluation metrics (§7.2).

Pure functions over Polars dataframes — easy to unit-test.
"""

from __future__ import annotations

import math

import polars as pl

from src.evaluation.splits import load_splits


def topic_accuracy(predictions: pl.DataFrame) -> dict:
    """`predictions` must contain doc_id, primary_topic, secondary_topics, jel_topic.

    Returns accuracy@1, accuracy@3, n_evaluated.
    """
    n = len(predictions)
    if n == 0:
        return {"n_evaluated": 0, "accuracy_at_1": None, "accuracy_at_3": None}

    correct1 = (predictions["primary_topic"] == predictions["jel_topic"]).sum()
    accuracy_at_1 = correct1 / n

    # @3: the JEL-implied topic appears in primary_topic OR secondary_topics
    accuracy_at_3 = predictions.with_columns(
        hit=(pl.col("primary_topic") == pl.col("jel_topic"))
        | pl.col("secondary_topics").list.contains(pl.col("jel_topic"))
    )["hit"].sum() / n
    return {
        "n_evaluated": n,
        "accuracy_at_1": float(accuracy_at_1),
        "accuracy_at_3": float(accuracy_at_3),
    }


def per_topic_precision_recall(predictions: pl.DataFrame) -> list[dict]:
    """Per-topic precision and recall using primary_topic vs. jel_topic."""
    if len(predictions) == 0:
        return []
    topics = sorted(set(predictions["primary_topic"].to_list()) | set(predictions["jel_topic"].to_list()))
    out = []
    for t in topics:
        tp = ((predictions["primary_topic"] == t) & (predictions["jel_topic"] == t)).sum()
        fp = ((predictions["primary_topic"] == t) & (predictions["jel_topic"] != t)).sum()
        fn = ((predictions["primary_topic"] != t) & (predictions["jel_topic"] == t)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        out.append(
            {
                "topic": t,
                "n_jel": int((predictions["jel_topic"] == t).sum()),
                "n_pred": int((predictions["primary_topic"] == t).sum()),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision) if precision is not None else None,
                "recall": float(recall) if recall is not None else None,
            }
        )
    return out


def topic_agreement(baseline: pl.DataFrame, dspy: pl.DataFrame) -> dict:
    """Inter-engine agreement on primary_topic. Joins on doc_id."""
    if len(baseline) == 0 or len(dspy) == 0:
        return {"n_compared": 0, "agreement_rate": None}
    joined = baseline.select(["doc_id", "primary_topic"]).join(
        dspy.select(["doc_id", pl.col("primary_topic").alias("primary_topic_dspy")]),
        on="doc_id",
        how="inner",
    )
    n = len(joined)
    if n == 0:
        return {"n_compared": 0, "agreement_rate": None}
    agree = (joined["primary_topic"] == joined["primary_topic_dspy"]).sum()
    return {"n_compared": n, "agreement_rate": float(agree / n)}


def ai_relevance_correlation(baseline: pl.DataFrame, dspy: pl.DataFrame) -> dict:
    """Pearson correlation of ai_relevance_score across engines."""
    joined = baseline.select(["doc_id", pl.col("ai_relevance_score").alias("a")]).join(
        dspy.select(["doc_id", pl.col("ai_relevance_score").alias("b")]),
        on="doc_id",
        how="inner",
    )
    a = joined["a"].drop_nulls().to_numpy()
    b = joined["b"].drop_nulls().to_numpy()
    n = min(len(a), len(b))
    if n < 2:
        return {"n_compared": int(n), "pearson_r": None}
    a = a[:n]
    b = b[:n]
    am = a.mean()
    bm = b.mean()
    num = ((a - am) * (b - bm)).sum()
    den = ((a - am) ** 2).sum() ** 0.5 * ((b - bm) ** 2).sum() ** 0.5
    r = float(num / den) if den > 0 else None
    return {"n_compared": int(n), "pearson_r": r}


def ai_framing_agreement(baseline: pl.DataFrame, dspy: pl.DataFrame) -> dict:
    """% agreement on ai_framing among docs with ai_relevance_score > 0.3 in BOTH."""
    joined = baseline.select(
        ["doc_id", "ai_relevance_score", "ai_framing"]
    ).join(
        dspy.select(
            [
                "doc_id",
                pl.col("ai_relevance_score").alias("ai_score_dspy"),
                pl.col("ai_framing").alias("framing_dspy"),
            ]
        ),
        on="doc_id",
        how="inner",
    ).filter((pl.col("ai_relevance_score") > 0.3) & (pl.col("ai_score_dspy") > 0.3))
    n = len(joined)
    if n == 0:
        return {"n_compared": 0, "agreement_rate": None}
    agree = (joined["ai_framing"] == joined["framing_dspy"]).sum()
    return {"n_compared": n, "agreement_rate": float(agree / n)}


def consistency(runs: list[pl.DataFrame], field: str) -> dict:
    """Stability metrics across `runs` (one DataFrame per repeated run, all on same docs).

    For categorical fields (e.g. primary_topic): % docs identical across all runs.
    For numeric fields (e.g. ai_relevance_score): mean within-doc std deviation.
    """
    if len(runs) < 2:
        return {"runs": len(runs), "metric": None}
    base = runs[0].select(["doc_id", field]).rename({field: f"{field}_0"})
    for i, r in enumerate(runs[1:], start=1):
        base = base.join(
            r.select(["doc_id", field]).rename({field: f"{field}_{i}"}),
            on="doc_id",
            how="inner",
        )
    cols = [f"{field}_{i}" for i in range(len(runs))]
    df = base
    if df.schema[cols[0]] in (pl.Float64, pl.Float32, pl.Int64, pl.Int32):
        # Within-doc standard deviation
        stds = []
        for row in df.select(cols).iter_rows():
            vals = [v for v in row if v is not None]
            if len(vals) >= 2:
                m = sum(vals) / len(vals)
                stds.append(math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)))
        if not stds:
            return {"runs": len(runs), "field": field, "mean_within_doc_std": None}
        return {
            "runs": len(runs),
            "field": field,
            "n_docs": len(stds),
            "mean_within_doc_std": float(sum(stds) / len(stds)),
        }
    else:
        # Categorical: stable iff all equal
        stable = 0
        total = 0
        for row in df.select(cols).iter_rows():
            total += 1
            if all(v == row[0] for v in row[1:]):
                stable += 1
        return {
            "runs": len(runs),
            "field": field,
            "n_docs": total,
            "stability_rate": float(stable / total) if total else None,
        }


def efficiency_summary(df: pl.DataFrame) -> dict:
    if len(df) == 0:
        return {"n": 0}
    return {
        "n": len(df),
        "avg_input_tokens": float(df["input_tokens"].mean()),
        "avg_output_tokens": float(df["output_tokens"].mean()),
        "avg_cache_read_tokens": float(df["cache_read_tokens"].mean()),
        "avg_total_tokens": float(df["tokens_used"].mean()),
        "avg_latency_ms": float(df["latency_ms"].mean()),
        "avg_cost_usd": float(df["cost_usd"].mean()),
        "total_cost_usd": float(df["cost_usd"].sum()),
        "parse_failures": int(df.filter(pl.col("classification_status") != "ok").height),
    }


def attach_jel_truth_for_test_split(predictions: pl.DataFrame) -> pl.DataFrame:
    """Filter predictions to NBER test-split docs and attach jel_topic.

    Caller passes the NBER predictions DataFrame. Uses the canonical splits file.
    """
    splits = load_splits().filter(pl.col("split") == "test")
    return predictions.join(splits.select(["doc_id", "jel_topic"]), on="doc_id", how="inner")
