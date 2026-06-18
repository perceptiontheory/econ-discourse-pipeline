"""Resumable Parquet writer for ClassifiedDocument records.

Strategy: append-only NDJSON sidecar (`*.results.jsonl`) per (source, engine).
On flush, the sidecar is consolidated into the canonical Parquet file. This
gives us crash-safe incremental writes with the simplicity of a Parquet output.

The composite cache key (sha256(...)) governs cache hits at the engine level;
this writer only cares about doc_id uniqueness within a (source, engine) pair.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import polars as pl

from src.classification.schemas import ClassifiedDocument
from src.utils.config import DATA_DIR


def _output_paths(source: str, engine: str) -> tuple[Path, Path]:
    base = DATA_DIR / "classified"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{source}_{engine}.parquet", base / f"{source}_{engine}.results.jsonl"


def _serialize(doc: ClassifiedDocument) -> str:
    return json.dumps(doc.model_dump(mode="json"), ensure_ascii=False)


def already_classified_ids(source: str, engine: str) -> set[str]:
    """Return doc_ids already present in either the Parquet output or the sidecar."""
    parquet_path, sidecar_path = _output_paths(source, engine)
    seen: set[str] = set()
    if parquet_path.exists():
        df = pl.read_parquet(parquet_path, columns=["doc_id"])
        seen.update(df["doc_id"].to_list())
    if sidecar_path.exists():
        with sidecar_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc_id = rec.get("doc_id")
                if doc_id:
                    seen.add(doc_id)
    return seen


class ResultWriter:
    """Append-and-consolidate writer."""

    def __init__(self, source: str, engine: str) -> None:
        self.source = source
        self.engine = engine
        self.parquet_path, self.sidecar_path = _output_paths(source, engine)
        self._lock = threading.Lock()
        self._fh = None  # type: ignore[assignment]

    def __enter__(self) -> ResultWriter:
        self.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.sidecar_path.open("a", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
        # Always consolidate on exit, even on error — partial sidecar is durable.
        try:
            self.consolidate()
        except Exception:  # noqa: BLE001
            # Don't mask original exception; the sidecar still has the data.
            if exc is None:
                raise

    def append(self, doc: ClassifiedDocument) -> None:
        line = _serialize(doc)
        with self._lock:
            assert self._fh is not None, "writer not entered"
            self._fh.write(line + "\n")
            self._fh.flush()

    def consolidate(self) -> Path:
        """Merge sidecar into Parquet, dedup by doc_id (last write wins).

        Idempotent — safe to call multiple times.
        """
        rows: list[dict] = []
        if self.parquet_path.exists():
            existing = pl.read_parquet(self.parquet_path)
            rows.extend(existing.to_dicts())
        if self.sidecar_path.exists():
            with self.sidecar_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rows.append(rec)
        if not rows:
            return self.parquet_path

        # Coerce datetime strings to datetime objects.
        for r in rows:
            v = r.get("classified_at")
            if isinstance(v, str):
                try:
                    r["classified_at"] = datetime.fromisoformat(v)
                except ValueError:
                    pass

        # Build with full schema scan so columns that are null in the first N
        # rows but populated later (e.g. ai_framing) don't crash schema inference.
        df = pl.DataFrame(rows, infer_schema_length=None)
        # Last write wins per doc_id.
        df = df.unique(subset=["doc_id"], keep="last")
        df.write_parquet(self.parquet_path)
        # Truncate sidecar after successful consolidation.
        self.sidecar_path.unlink(missing_ok=True)
        return self.parquet_path
