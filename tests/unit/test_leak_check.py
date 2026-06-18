from __future__ import annotations

import polars as pl

from src.evaluation import leak_check


def test_leak_check_passes_on_disjoint_splits(tmp_path, monkeypatch):
    df = pl.DataFrame(
        [
            {"doc_id": "a", "split": "train", "jel_topic": "t"},
            {"doc_id": "b", "split": "dev", "jel_topic": "t"},
            {"doc_id": "c", "split": "test", "jel_topic": "t"},
        ]
    )
    monkeypatch.setattr(leak_check, "load_splits", lambda: df)
    out = leak_check.assert_test_split_held_out()
    assert out["test_train_overlap"] == 0
    assert out["test_dev_overlap"] == 0


def test_leak_check_raises_on_overlap(monkeypatch):
    df = pl.DataFrame(
        [
            {"doc_id": "a", "split": "train", "jel_topic": "t"},
            {"doc_id": "a", "split": "test", "jel_topic": "t"},
        ]
    )
    monkeypatch.setattr(leak_check, "load_splits", lambda: df)
    import pytest

    with pytest.raises(AssertionError):
        leak_check.assert_test_split_held_out()
