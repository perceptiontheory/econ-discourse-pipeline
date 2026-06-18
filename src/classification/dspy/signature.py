"""DSPy Signature for the classification task.

The signature is constructed from the same taxonomy used by the baseline,
so taxonomy_version is a shared variable. Inputs/outputs match the schema
the baseline produces (after JSON parsing).
"""

from __future__ import annotations

from typing import Literal

import dspy

from src.utils.config import load_taxonomy

_TAX = load_taxonomy()
TOPIC_KEYS: tuple[str, ...] = tuple(_TAX["topics"].keys())
AI_SUBTOPICS: tuple[str, ...] = tuple(_TAX["ai_subtopics"])
AI_FRAMINGS: tuple[str, ...] = ("opportunity", "risk", "neutral", "mixed")

TopicLiteral = Literal[*TOPIC_KEYS]  # type: ignore[valid-type]
FramingLiteral = Literal[*AI_FRAMINGS]  # type: ignore[valid-type]


class ClassifyEconomicText(dspy.Signature):
    """Classify a single economic text (NBER abstract or BIS speech) along
    topic and AI-relevance dimensions, using the project taxonomy.

    primary_topic must be exactly one of the taxonomy keys. secondary_topics
    is a list of zero to three additional matching topic keys (excluding the
    primary). topic_confidence and ai_relevance_score are floats in [0, 1].
    When ai_relevance_score > 0.3, ai_framing is one of the four allowed
    framings and ai_subtopics names zero or more subtopic tags from the
    taxonomy. When ai_relevance_score <= 0.3, ai_framing is None and
    ai_subtopics is empty.
    """

    source: str = dspy.InputField(desc="'nber' or 'bis'")
    date: str = dspy.InputField(desc="ISO date of the text")
    title: str = dspy.InputField(desc="Document title")
    cleaned_text: str = dspy.InputField(desc="Full text body, preprocessed")

    primary_topic: TopicLiteral = dspy.OutputField(  # type: ignore[valid-type]
        desc="Single best-fit topic key from the taxonomy"
    )
    secondary_topics: list[str] = dspy.OutputField(
        desc="Up to 3 additional topic keys; do not include primary_topic"
    )
    topic_confidence: float = dspy.OutputField(desc="Self-reported confidence in [0, 1]")
    ai_relevance_score: float = dspy.OutputField(
        desc="How much AI/automation is engaged with, in [0, 1]"
    )
    ai_framing: FramingLiteral | None = dspy.OutputField(  # type: ignore[valid-type]
        desc="Required when ai_relevance_score > 0.3; otherwise null"
    )
    ai_subtopics: list[str] = dspy.OutputField(
        desc="Subtopic tags; empty list when ai_relevance_score <= 0.3"
    )
