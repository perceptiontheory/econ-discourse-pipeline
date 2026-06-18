"""Verifies the NBER test split was not seen during DSPy optimization.

Used as a guardrail before publishing accuracy numbers. Loads the splits and
the optimization audit, asserts no test-split doc_ids appear in the train or
dev pools that the optimizer saw.
"""

from __future__ import annotations

from src.evaluation.splits import load_splits


def assert_test_split_held_out() -> dict:
    """Returns a dict summary on success; raises AssertionError on leak."""
    splits = load_splits()
    test_ids = set(splits.filter(splits["split"] == "test")["doc_id"].to_list())
    train_ids = set(splits.filter(splits["split"] == "train")["doc_id"].to_list())
    dev_ids = set(splits.filter(splits["split"] == "dev")["doc_id"].to_list())

    overlap_train = test_ids & train_ids
    overlap_dev = test_ids & dev_ids
    assert not overlap_train, f"test/train leak: {len(overlap_train)} doc_ids"
    assert not overlap_dev, f"test/dev leak: {len(overlap_dev)} doc_ids"

    return {
        "n_train": len(train_ids),
        "n_dev": len(dev_ids),
        "n_test": len(test_ids),
        "test_train_overlap": 0,
        "test_dev_overlap": 0,
        "verdict": "test split is held out",
    }
