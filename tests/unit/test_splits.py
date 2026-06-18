from __future__ import annotations

from src.evaluation.splits import assign_unambiguous_topic, jel_to_topic


def test_jel_to_topic_longest_prefix_wins():
    mapping = [
        ("O33", "ai_automation"),
        ("O3", "growth_productivity"),
        ("O", "growth_productivity"),
    ]
    mapping.sort(key=lambda x: -len(x[0]))
    assert jel_to_topic("O33", mapping) == "ai_automation"
    assert jel_to_topic("O34", mapping) == "growth_productivity"


def test_unambiguous_assignment():
    mapping = [
        ("E4", "monetary_policy"),
        ("E5", "monetary_policy"),
        ("J", "labor_markets"),
    ]
    mapping.sort(key=lambda x: -len(x[0]))
    # All map to monetary_policy
    assert assign_unambiguous_topic(["E4", "E52"], mapping) == "monetary_policy"
    # Mixed → ambiguous
    assert assign_unambiguous_topic(["E4", "J23"], mapping) is None
    # Single mapped + one unmapped → unambiguous (unmapped ignored)
    assert assign_unambiguous_topic(["E4", "Z19"], mapping) == "monetary_policy"
    # All unmapped → ambiguous (no signal)
    assert assign_unambiguous_topic(["Z19"], mapping) is None
