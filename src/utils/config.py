"""Config loading helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_pipeline_config() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "pipeline.yaml")


@lru_cache(maxsize=1)
def load_taxonomy() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "taxonomy.yaml")


@lru_cache(maxsize=1)
def load_institutions() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "institutions.yaml")
