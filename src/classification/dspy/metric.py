"""Metric used by MIPROv2 to score candidate prompts/programs.

Per §6.2:
  1.0 * exact match on primary_topic
  + 0.5 * Jaccard overlap on secondary_topics

Both engines and the metric agree on the canonical topic key set.
"""

from __future__ import annotations

import dspy

from src.classification.dspy.signature import TOPIC_KEYS


def topic_metric(example: dspy.Example, prediction, trace=None) -> float:
    """example.expected_primary_topic + example.expected_secondary_topics drive scoring."""
    expected_primary = (getattr(example, "expected_primary_topic", "") or "").strip().lower()
    pred_primary = (getattr(prediction, "primary_topic", "") or "").strip().lower()
    score = 0.0
    if expected_primary and pred_primary == expected_primary:
        score += 1.0

    expected_sec = set(getattr(example, "expected_secondary_topics", []) or [])
    pred_sec = {
        s.strip().lower()
        for s in (getattr(prediction, "secondary_topics", []) or [])
        if s and s.strip().lower() in set(TOPIC_KEYS)
    }
    if expected_sec or pred_sec:
        union = expected_sec | pred_sec
        inter = expected_sec & pred_sec
        jaccard = (len(inter) / len(union)) if union else 0.0
        score += 0.5 * jaccard

    return score
