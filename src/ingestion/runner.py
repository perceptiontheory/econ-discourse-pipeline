"""End-to-end ingestion runner: fetch, parse, write Parquet."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import typer

from src.ingestion.base import SourceAdapter
from src.ingestion.bis import BISAdapter
from src.ingestion.nber import NBERAdapter
from src.ingestion.schemas import RawDocument
from src.utils.config import DATA_DIR

log = logging.getLogger(__name__)

ADAPTERS: dict[str, type[SourceAdapter]] = {
    "nber": NBERAdapter,
    "bis": BISAdapter,
}


def _docs_to_dataframe(docs: Iterator[RawDocument]) -> pl.DataFrame:
    rows: list[dict] = []
    for doc in docs:
        rows.append(doc.model_dump(mode="python"))
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows)


def _write(adapter: SourceAdapter) -> Path:
    out = DATA_DIR / "processed" / f"{adapter.source_name}_documents.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = _docs_to_dataframe(adapter.parse())
    if len(df) == 0:
        typer.echo(f"  {adapter.source_name}: 0 documents (nothing written)")
        return out
    df.write_parquet(out)
    typer.echo(f"  {adapter.source_name}: {len(df)} documents -> {out.name}")
    return out


def run_ingest(*, source: str = "all", skip_download: bool = False) -> None:
    targets: list[str]
    if source == "all":
        targets = ["nber", "bis"]
    elif source in ADAPTERS:
        targets = [source]
    else:
        raise typer.BadParameter(f"unknown source: {source}")

    for name in targets:
        adapter = ADAPTERS[name]()
        if not skip_download:
            typer.echo(f"Fetching {name}...")
            adapter.fetch()
        else:
            typer.echo(f"Skipping download for {name} (using existing data/raw/{name})")
        typer.echo(f"Parsing {name}...")
        _write(adapter)
