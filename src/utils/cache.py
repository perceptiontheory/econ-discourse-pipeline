"""Document-level result cache (§3.4).

Key = sha256(doc_hash + engine_name + model + prompt_version + taxonomy_version).
Stored as one JSON file per key under `data/cache/`. Changing any input
component invalidates naturally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.utils.config import DATA_DIR


def compute_cache_key(
    *,
    doc_hash: str,
    engine_name: str,
    model: str,
    prompt_version: str,
    taxonomy_version: str,
) -> str:
    payload = "|".join([doc_hash, engine_name, model, prompt_version, taxonomy_version])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResultCache:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory) if directory else DATA_DIR / "cache"
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(value, f, default=str)
        tmp.replace(path)

    def has(self, key: str) -> bool:
        return self._path(key).exists()
