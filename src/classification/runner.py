"""Classification runner — drives an engine over a source's documents.

Responsibilities:
  - load preprocessed documents
  - filter by sample/seed if requested
  - skip docs already classified (cache OR Parquet output)
  - dry-run cost estimate
  - hard/soft cap enforcement
  - parallel execution (configurable concurrency)
  - per-call result cache writes
  - run-log + runs.jsonl on completion
"""

from __future__ import annotations

import logging
import random
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import polars as pl
import typer
from tqdm import tqdm

from src.classification.base import ClassificationEngine
from src.classification.schemas import ClassifiedDocument
from src.ingestion.schemas import RawDocument
from src.output.writer import ResultWriter, already_classified_ids
from src.utils.cache import ResultCache, compute_cache_key
from src.utils.config import DATA_DIR, load_pipeline_config
from src.utils.cost import (
    CostCapExceeded,
    RunStats,
    TokenUsage,
    append_run_log,
    cost_for_usage,
    cumulative_spend,
    enforce_caps,
)

log = logging.getLogger(__name__)

# Heuristic averages for dry-run estimation. Tuned after the sample-50 run.
# 4 chars/token is the standard rough estimate for English.
CHARS_PER_TOKEN = 4.0
SYSTEM_PROMPT_TOKENS = 2178  # baseline v1.0.0 measured (must be >2048 for sonnet-4-6 cache)
OUTPUT_TOKENS_PER_CALL = 250  # mean output tokens per classification (incl. <thinking>)


def _load_documents(source: str) -> list[RawDocument]:
    path = DATA_DIR / "processed" / f"{source}_documents.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing {path} — run `make ingest` first")
    df = pl.read_parquet(path)
    return [RawDocument(**row) for row in df.iter_rows(named=True)]


def _select_sample(docs: list[RawDocument], n: int | None, seed: int) -> list[RawDocument]:
    if n is None or n >= len(docs):
        return docs
    rng = random.Random(seed)
    return rng.sample(docs, n)


def _estimate_run_cost(
    docs: list[RawDocument], *, model: str, prompt_caching: bool
) -> tuple[float, int, int]:
    """Estimate (USD cost, total input tokens, total output tokens).

    Assumes:
      - first call pays cache_write on the system block;
      - all subsequent calls within cache TTL pay cache_read on the system block;
      - per-doc user content is straight input tokens.
    """
    pricing = load_pipeline_config()["pricing"][model]
    n = len(docs)
    if n == 0:
        return 0.0, 0, 0
    user_tokens = sum(int(len(d.cleaned_text) / CHARS_PER_TOKEN) + 50 for d in docs)
    output_tokens = OUTPUT_TOKENS_PER_CALL * n

    if prompt_caching:
        # 1 cache write + (n-1) cache reads on the system block
        cache_write_tokens = SYSTEM_PROMPT_TOKENS
        cache_read_tokens = SYSTEM_PROMPT_TOKENS * (n - 1)
        input_tokens = user_tokens
        cost = (
            input_tokens * pricing["input"]
            + output_tokens * pricing["output"]
            + cache_write_tokens * pricing["cache_write"]
            + cache_read_tokens * pricing["cache_read"]
        ) / 1_000_000.0
    else:
        input_tokens = user_tokens + SYSTEM_PROMPT_TOKENS * n
        cost = (
            input_tokens * pricing["input"]
            + output_tokens * pricing["output"]
        ) / 1_000_000.0
    return cost, input_tokens, output_tokens


def run_classify(
    *,
    engine: str,
    source: str,
    sample: int | None,
    dry_run: bool,
    max_cost: float | None,
    override_cost_cap: bool,
    seed: int,
) -> None:
    sources = ["nber", "bis"] if source == "all" else [source]
    cfg = load_pipeline_config()
    concurrency = int(cfg["classification"].get("concurrency", 4))

    # Build the engine.
    if engine == "baseline":
        from src.classification.baseline.engine import BaselineEngine

        eng: ClassificationEngine = BaselineEngine()
    elif engine == "dspy":
        from src.classification.dspy.engine import DSPyEngine  # implemented in Phase 3

        eng = DSPyEngine()
    else:
        raise typer.BadParameter(f"unknown engine: {engine}")

    # Aggregate cost estimate across sources for the cap check.
    per_source: list[tuple[str, list[RawDocument], float]] = []
    total_estimate = 0.0
    for s in sources:
        docs = _load_documents(s)
        docs = _select_sample(docs, sample, seed)
        # Skip docs already classified (parquet OR cache hit).
        existing = already_classified_ids(s, engine)
        cache = ResultCache()
        from src.utils.config import load_taxonomy

        tax_v = load_taxonomy()["taxonomy_version"]
        pending: list[RawDocument] = []
        cached_hits = 0
        for d in docs:
            if d.doc_id in existing:
                continue
            key = compute_cache_key(
                doc_hash=d.doc_hash,
                engine_name=eng.engine_name,
                model=eng.model,
                prompt_version=eng.prompt_version,
                taxonomy_version=tax_v,
            )
            if cache.has(key):
                cached_hits += 1
                continue
            pending.append(d)
        est, _, _ = _estimate_run_cost(
            pending, model=eng.model, prompt_caching=cfg["classification"]["prompt_caching"]
        )
        per_source.append((s, pending, est))
        total_estimate += est
        typer.echo(
            f"  {s}: {len(pending)} pending ({len(docs)} total, "
            f"{len(existing)} already in output, {cached_hits} cache hits) -> est. ${est:.2f}"
        )

    typer.echo(f"Total estimated cost: ${total_estimate:.2f}")

    if max_cost is not None and total_estimate > max_cost:
        typer.echo(f"Estimated ${total_estimate:.2f} > --max-cost ${max_cost:.2f}; aborting.")
        raise typer.Exit(1)

    try:
        current, projected = enforce_caps(total_estimate, override=override_cost_cap)
    except CostCapExceeded as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None

    cfg_costs = cfg["cost_controls"]
    if projected > float(cfg_costs["soft_cap_usd"]):
        typer.echo(
            f"WARNING: projected total ${projected:.2f} exceeds soft cap "
            f"${cfg_costs['soft_cap_usd']:.2f} (current: ${current:.2f})."
        )

    if dry_run:
        typer.echo("Dry run — no API calls made.")
        return

    # Execute.
    for s, pending, _est in per_source:
        if not pending:
            continue
        run_id = uuid.uuid4().hex[:12]
        stats = RunStats(
            run_id=run_id,
            engine=eng.engine_name,
            source=s,
            model=eng.model,
            prompt_version=eng.prompt_version,
            taxonomy_version=cfg.get("taxonomy_version", "v1.0.0") or "v1.0.0",
        )
        # taxonomy version comes from config/taxonomy.yaml not pipeline.yaml
        from src.utils.config import load_taxonomy

        stats.taxonomy_version = load_taxonomy()["taxonomy_version"]
        cache = ResultCache()
        typer.echo(f"\n[{s}] running {eng.engine_name} on {len(pending)} docs (run_id={run_id})")

        # Warmup call: classify the first doc serially so the system-prompt
        # cache is populated before the parallel burst. Without this, the first
        # `concurrency` parallel requests each pay cache_creation simultaneously.
        # Cheap insurance — pays for itself after ~10 docs.
        warmup_doc = pending[0]
        warmup_result: ClassifiedDocument | None = None
        with ResultWriter(source=s, engine=eng.engine_name) as writer:
            warmup_key = compute_cache_key(
                doc_hash=warmup_doc.doc_hash,
                engine_name=eng.engine_name,
                model=eng.model,
                prompt_version=eng.prompt_version,
                taxonomy_version=stats.taxonomy_version,
            )
            hit = cache.get(warmup_key)
            if hit is not None:
                warmup_result = ClassifiedDocument.model_validate(hit)
                stats.add_cached()
            else:
                warmup_result = eng.classify(warmup_doc)
                if warmup_result.classification_status in ("ok", "parse_failed"):
                    cache.put(warmup_key, warmup_result.model_dump(mode="json"))
                usage = TokenUsage(
                    input_tokens=warmup_result.input_tokens,
                    output_tokens=warmup_result.output_tokens,
                    cache_creation_tokens=warmup_result.cache_creation_tokens,
                    cache_read_tokens=warmup_result.cache_read_tokens,
                )
                stats.add_call(
                    usage,
                    cost_for_usage(usage, eng.model),
                    failed=warmup_result.classification_status != "ok",
                )
            writer.append(warmup_result)
            remaining = pending[1:]

            # Bind stats and cache as defaults so the closure refers to *this*
            # iteration's instances rather than the loop-final values.
            def _classify_one(
                doc: RawDocument,
                _stats: RunStats = stats,
                _cache: ResultCache = cache,
            ) -> ClassifiedDocument:
                key = compute_cache_key(
                    doc_hash=doc.doc_hash,
                    engine_name=eng.engine_name,
                    model=eng.model,
                    prompt_version=eng.prompt_version,
                    taxonomy_version=_stats.taxonomy_version,
                )
                hit = _cache.get(key)
                if hit is not None:
                    _stats.add_cached()
                    return ClassifiedDocument.model_validate(hit)
                result = eng.classify(doc)
                # Persist to cache on success or on parse_failed (so we don't re-spend).
                if result.classification_status in ("ok", "parse_failed"):
                    _cache.put(key, result.model_dump(mode="json"))
                usage = TokenUsage(
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cache_creation_tokens=result.cache_creation_tokens,
                    cache_read_tokens=result.cache_read_tokens,
                )
                _stats.add_call(
                    usage,
                    cost_for_usage(usage, eng.model),
                    failed=result.classification_status != "ok",
                )
                return result

            if remaining:
                with ThreadPoolExecutor(max_workers=concurrency) as ex:
                    futures = {ex.submit(_classify_one, d): d for d in remaining}
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"  {s}/{eng.engine_name}",
                    ):
                        try:
                            result = fut.result()
                        except Exception as e:  # noqa: BLE001
                            log.exception("classification crashed: %s", e)
                            continue
                        writer.append(result)

        stats.ended_at = datetime.now(UTC).isoformat()
        append_run_log(stats)
        typer.echo(
            f"[{s}] done: {stats.docs_processed} processed "
            f"({stats.docs_failed} failed, {stats.docs_cached} cached), "
            f"actual cost: ${stats.cost_usd:.2f}, total spend: ${cumulative_spend():.2f}"
        )
