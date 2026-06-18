from __future__ import annotations

from src.utils.cache import ResultCache, compute_cache_key


def test_cache_key_changes_when_any_component_changes():
    base = dict(
        doc_hash="h",
        engine_name="baseline",
        model="claude-sonnet-4-6",
        prompt_version="v1.0.0",
        taxonomy_version="v1.0.0",
    )
    k0 = compute_cache_key(**base)
    for field in base:
        new = base | {field: base[field] + "_x"}
        assert compute_cache_key(**new) != k0, f"key did not change when {field} changed"


def test_cache_roundtrip(tmp_path):
    cache = ResultCache(directory=tmp_path)
    key = "abc"
    assert not cache.has(key)
    cache.put(key, {"foo": "bar", "n": 1})
    assert cache.has(key)
    assert cache.get(key) == {"foo": "bar", "n": 1}
