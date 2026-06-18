from __future__ import annotations

import pytest

from src.classification.parsing import parse_classification_json


def test_parse_clean_json():
    text = '{"primary_topic": "monetary_policy", "ai_relevance_score": 0.1}'
    out = parse_classification_json(text)
    assert out["primary_topic"] == "monetary_policy"


def test_parse_with_thinking_block():
    text = (
        "<thinking>This abstract is about Fed policy.</thinking>\n"
        '{"primary_topic": "monetary_policy", "secondary_topics": [], "topic_confidence": 0.9, '
        '"ai_relevance_score": 0.0, "ai_framing": null, "ai_subtopics": []}'
    )
    out = parse_classification_json(text)
    assert out["primary_topic"] == "monetary_policy"
    assert out["topic_confidence"] == 0.9


def test_parse_with_code_fence():
    text = '```json\n{"primary_topic": "trade", "ai_relevance_score": 0.0}\n```'
    out = parse_classification_json(text)
    assert out["primary_topic"] == "trade"


def test_parse_with_thinking_and_fence():
    text = (
        "<thinking>brief reasoning</thinking>\n"
        '```json\n{"primary_topic": "labor_markets"}\n```'
    )
    out = parse_classification_json(text)
    assert out["primary_topic"] == "labor_markets"


def test_parse_handles_nested_braces_in_strings():
    text = '{"primary_topic": "ai_automation", "note": "uses {curly} braces"}'
    out = parse_classification_json(text)
    assert out["note"] == "uses {curly} braces"


def test_parse_raises_on_no_json():
    with pytest.raises(ValueError):
        parse_classification_json("nothing here")
