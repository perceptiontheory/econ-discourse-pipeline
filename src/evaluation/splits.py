"""NBER train/dev/test split using the unambiguous-JEL rule (§5.3, §7.1).

Deterministic split (seed from config). Persisted to data/splits/nber_splits.parquet
and never regenerated unless the file is deleted by the user.
"""

from __future__ import annotations

import logging
import random

import polars as pl
import typer

from src.utils.config import DATA_DIR, load_pipeline_config, load_taxonomy

log = logging.getLogger(__name__)

SPLITS_PATH = DATA_DIR / "splits" / "nber_splits.parquet"


def _build_jel_to_topic_map() -> list[tuple[str, str]]:
    """Returns a list of (prefix, topic) sorted longest-first for prefix matching."""
    tax = load_taxonomy()
    mapping: list[tuple[str, str]] = []
    for topic, body in tax["topics"].items():
        for pfx in body.get("jel_prefixes", []) or []:
            mapping.append((pfx.upper(), topic))
    mapping.sort(key=lambda x: -len(x[0]))
    return mapping


def jel_to_topic(jel_code: str, mapping: list[tuple[str, str]]) -> str | None:
    j = jel_code.upper()
    for pfx, topic in mapping:
        if j.startswith(pfx):
            return topic
    return None


def assign_unambiguous_topic(jels: list[str], mapping: list[tuple[str, str]]) -> str | None:
    """Returns the single primary topic if all mapped JEL codes agree; else None.

    A paper is considered unambiguous when every one of its JELs that maps
    to ANY topic in our taxonomy maps to the SAME topic. JELs that map to no
    topic are ignored. If no JELs map at all, the paper is ambiguous (return None).
    """
    topics = set()
    for j in jels:
        t = jel_to_topic(j, mapping)
        if t is not None:
            topics.add(t)
    if len(topics) == 1:
        return next(iter(topics))
    return None


def build_splits(*, force: bool = False) -> pl.DataFrame:
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SPLITS_PATH.exists() and not force:
        typer.echo(f"Splits already exist at {SPLITS_PATH} (--force to rebuild)")
        return pl.read_parquet(SPLITS_PATH)

    cfg = load_pipeline_config()
    seed = int(cfg["splits"]["random_seed"])
    train_share = float(cfg["splits"]["nber"]["train"])
    dev_share = float(cfg["splits"]["nber"]["dev"])
    # test_share = 1 - train - dev (remaining)

    nber_path = DATA_DIR / "processed" / "nber_documents.parquet"
    if not nber_path.exists():
        raise FileNotFoundError(f"missing {nber_path} — run `make ingest` first")
    nber = pl.read_parquet(nber_path)

    mapping = _build_jel_to_topic_map()

    rows: list[dict] = []
    for r in nber.iter_rows(named=True):
        jels = r.get("jel_codes") or []
        topic = assign_unambiguous_topic(list(jels), mapping)
        if topic is None:
            continue
        rows.append({"doc_id": r["doc_id"], "jel_topic": topic})

    if not rows:
        raise RuntimeError("no unambiguous-JEL papers — taxonomy mapping issue?")

    rng = random.Random(seed)
    # Stratified split per topic for balance.
    by_topic: dict[str, list[str]] = {}
    for r in rows:
        by_topic.setdefault(r["jel_topic"], []).append(r["doc_id"])

    out: list[dict] = []
    for topic, ids in by_topic.items():
        ids_sorted = sorted(ids)  # determinism independent of dict order
        rng.shuffle(ids_sorted)
        n = len(ids_sorted)
        n_train = int(round(n * train_share))
        n_dev = int(round(n * dev_share))
        for i, doc_id in enumerate(ids_sorted):
            if i < n_train:
                split = "train"
            elif i < n_train + n_dev:
                split = "dev"
            else:
                split = "test"
            out.append({"doc_id": doc_id, "jel_topic": topic, "split": split})

    df = pl.DataFrame(out).sort("doc_id")
    df.write_parquet(SPLITS_PATH)

    counts = df.group_by("split").agg(pl.len().alias("n")).sort("split")
    typer.echo(f"Wrote splits to {SPLITS_PATH}: total {len(df)} unambiguous papers")
    typer.echo(str(counts))

    by_split_topic = (
        df.group_by(["split", "jel_topic"]).agg(pl.len().alias("n")).sort(["split", "jel_topic"])
    )
    typer.echo("Stratified topic distribution:")
    typer.echo(str(by_split_topic))

    return df


def load_splits() -> pl.DataFrame:
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"missing {SPLITS_PATH} — run `make splits` first")
    return pl.read_parquet(SPLITS_PATH)
