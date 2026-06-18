"""Evaluation runner — produces reports/comparison.json and consistency stats.

Run order (idempotent except for consistency, which runs new API calls):
  1. Topic accuracy on NBER test split (baseline + dspy).
  2. Inter-engine agreement on both sources.
  3. Consistency: 3 repeat runs on a sampled 100 docs per source per engine.
  4. Efficiency summary.

Writes `reports/comparison.json`.
"""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import typer
from tqdm import tqdm

from src.evaluation.metrics import (
    ai_framing_agreement,
    ai_relevance_correlation,
    attach_jel_truth_for_test_split,
    consistency,
    efficiency_summary,
    per_topic_precision_recall,
    topic_accuracy,
    topic_agreement,
)
from src.ingestion.schemas import RawDocument
from src.utils.config import DATA_DIR, REPO_ROOT, load_pipeline_config, load_taxonomy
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

REPORTS_DIR = REPO_ROOT / "reports"
CONSISTENCY_DIR = DATA_DIR / "classified" / "consistency"


def _load_classified(source: str, engine: str) -> pl.DataFrame:
    path = DATA_DIR / "classified" / f"{source}_{engine}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing {path} — run classify-{engine}")
    return pl.read_parquet(path).filter(pl.col("classification_status") == "ok")


def _full_classified_with_failures(source: str, engine: str) -> pl.DataFrame:
    path = DATA_DIR / "classified" / f"{source}_{engine}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing {path} — run classify-{engine}")
    return pl.read_parquet(path)


def _select_consistency_sample(
    source: str, *, sample_size: int, seed: int
) -> list[RawDocument]:
    docs_df = pl.read_parquet(DATA_DIR / "processed" / f"{source}_documents.parquet")
    rng = random.Random(seed)
    indices = rng.sample(range(len(docs_df)), min(sample_size, len(docs_df)))
    rows = docs_df[indices].to_dicts()
    return [RawDocument(**r) for r in rows]


def _run_consistency_pass(
    *,
    source: str,
    engine_name: str,
    docs: list[RawDocument],
    pass_idx: int,
    override_cost_cap: bool,
) -> Path:
    """One repeated classification pass; writes a separate parquet per pass.

    Bypasses the regular cache so we get a fresh sample each pass.
    """
    if engine_name == "baseline":
        from src.classification.baseline.engine import BaselineEngine

        eng = BaselineEngine()
    elif engine_name == "dspy":
        from src.classification.dspy.engine import DSPyEngine

        eng = DSPyEngine()
    else:
        raise ValueError(f"unknown engine: {engine_name}")

    out_dir = CONSISTENCY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source}_{engine_name}_pass{pass_idx}.parquet"
    if out_path.exists():
        typer.echo(f"  pass {pass_idx} already exists at {out_path}")
        return out_path

    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = []
    tax_v = load_taxonomy()["taxonomy_version"]
    stats = RunStats(
        run_id=uuid.uuid4().hex[:12],
        engine=f"{engine_name}_consistency",
        source=source,
        model=eng.model,
        prompt_version=eng.prompt_version,
        taxonomy_version=tax_v,
    )
    concurrency = int(load_pipeline_config()["classification"].get("concurrency", 4))
    # Warmup: classify the first doc serially so the system-prompt cache is
    # populated before the parallel burst (only effective for the baseline,
    # which uses prompt caching; DSPy gets a small no-op).
    if docs:
        warmup = eng.classify(docs[0])
        rows.append(warmup.model_dump(mode="json"))
        usage = TokenUsage(
            input_tokens=warmup.input_tokens,
            output_tokens=warmup.output_tokens,
            cache_creation_tokens=warmup.cache_creation_tokens,
            cache_read_tokens=warmup.cache_read_tokens,
        )
        stats.add_call(
            usage,
            cost_for_usage(usage, eng.model),
            failed=warmup.classification_status != "ok",
        )

    remaining = docs[1:]
    if remaining:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = {ex.submit(eng.classify, d): d for d in remaining}
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"  consistency {source}/{engine_name}/pass{pass_idx}",
            ):
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.exception("consistency classify crashed: %s", e)
                    continue
                usage = TokenUsage(
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cache_creation_tokens=result.cache_creation_tokens,
                    cache_read_tokens=result.cache_read_tokens,
                )
                stats.add_call(
                    usage,
                    cost_for_usage(usage, eng.model),
                    failed=result.classification_status != "ok",
                )
                rows.append(result.model_dump(mode="json"))

    if rows:
        for r in rows:
            v = r.get("classified_at")
            if isinstance(v, str):
                r["classified_at"] = datetime.fromisoformat(v)
        df = pl.DataFrame(rows, infer_schema_length=None)
        df.write_parquet(out_path)
    append_run_log(stats)
    typer.echo(
        f"  pass {pass_idx} done: ${stats.cost_usd:.2f}, {stats.docs_failed} failed"
    )
    return out_path


def _consistency_for_engine(
    *, engine: str, n_runs: int, sample_size: int, seed: int, override_cost_cap: bool
) -> dict:
    out: dict[str, dict] = {"engine": engine, "by_source": {}}
    for source in ("nber", "bis"):
        docs = _select_consistency_sample(source, sample_size=sample_size, seed=seed)
        passes: list[pl.DataFrame] = []
        for i in range(n_runs):
            p = _run_consistency_pass(
                source=source,
                engine_name=engine,
                docs=docs,
                pass_idx=i,
                override_cost_cap=override_cost_cap,
            )
            passes.append(pl.read_parquet(p).filter(pl.col("classification_status") == "ok"))

        out["by_source"][source] = {
            "n_runs": n_runs,
            "topic_stability": consistency(passes, "primary_topic"),
            "ai_score_stability": consistency(passes, "ai_relevance_score"),
        }
    return out


def run_evaluate(*, consistency: bool = True, override_cost_cap: bool = False) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_pipeline_config()

    # ---- 0. Methodological guardrail: assert test-split was held out ----
    from src.evaluation.leak_check import assert_test_split_held_out

    leak_check_summary = assert_test_split_held_out()
    typer.echo(f"Leak check: {leak_check_summary['verdict']}")

    # ---- 1. Topic accuracy (NBER test split only) ----
    nber_baseline = _load_classified("nber", "baseline")
    nber_dspy = _load_classified("nber", "dspy")
    bl_test = attach_jel_truth_for_test_split(nber_baseline)
    ds_test = attach_jel_truth_for_test_split(nber_dspy)
    accuracy_block = {
        "baseline": {
            **topic_accuracy(bl_test),
            "per_topic": per_topic_precision_recall(bl_test),
        },
        "dspy": {
            **topic_accuracy(ds_test),
            "per_topic": per_topic_precision_recall(ds_test),
        },
        "framing_note": (
            "Accuracy measured against author-assigned JEL codes (unambiguous-only "
            "rule). JEL labels are a partial, noisy proxy — not ground truth."
        ),
    }

    # ---- 2. Inter-engine agreement (both sources) ----
    bis_baseline = _load_classified("bis", "baseline")
    bis_dspy = _load_classified("bis", "dspy")

    agreement_block = {}
    for source, bl, ds in [
        ("nber", nber_baseline, nber_dspy),
        ("bis", bis_baseline, bis_dspy),
    ]:
        agreement_block[source] = {
            "topic_agreement": topic_agreement(bl, ds),
            "ai_relevance_correlation": ai_relevance_correlation(bl, ds),
            "ai_framing_agreement": ai_framing_agreement(bl, ds),
        }

    # ---- 3. Consistency ----
    consistency_block = None
    if consistency:
        sample_size = int(cfg["evaluation"]["consistency_sample_size"])
        n_runs = int(cfg["evaluation"]["consistency_runs"])
        seed = int(cfg["evaluation"].get("random_seed", 42))

        # Quick cost projection
        nber_cost_per_doc = float(nber_baseline["cost_usd"].mean()) if len(nber_baseline) else 0.005
        bis_cost_per_doc = float(bis_baseline["cost_usd"].mean()) if len(bis_baseline) else 0.015
        est = (nber_cost_per_doc + bis_cost_per_doc) * sample_size * n_runs * 2  # 2 engines
        typer.echo(f"Estimated consistency-eval cost: ~${est:.2f}")
        try:
            enforce_caps(est, override=override_cost_cap)
        except CostCapExceeded as e:
            typer.echo(str(e))
            raise typer.Exit(1) from None

        consistency_block = {
            "baseline": _consistency_for_engine(
                engine="baseline",
                n_runs=n_runs,
                sample_size=sample_size,
                seed=seed,
                override_cost_cap=override_cost_cap,
            ),
            "dspy": _consistency_for_engine(
                engine="dspy",
                n_runs=n_runs,
                sample_size=sample_size,
                seed=seed,
                override_cost_cap=override_cost_cap,
            ),
        }

    # ---- 4. Efficiency ----
    full_baseline_nber = _full_classified_with_failures("nber", "baseline")
    full_baseline_bis = _full_classified_with_failures("bis", "baseline")
    full_dspy_nber = _full_classified_with_failures("nber", "dspy")
    full_dspy_bis = _full_classified_with_failures("bis", "dspy")
    efficiency_block = {
        "baseline": {
            "nber": efficiency_summary(full_baseline_nber),
            "bis": efficiency_summary(full_baseline_bis),
        },
        "dspy": {
            "nber": efficiency_summary(full_dspy_nber),
            "bis": efficiency_summary(full_dspy_bis),
        },
    }

    # ---- Assemble report ----
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": cfg["classification"]["model"],
        "taxonomy_version": load_taxonomy()["taxonomy_version"],
        "cumulative_spend_usd": cumulative_spend(),
        "leak_check": leak_check_summary,
        "topic_accuracy_nber_test": accuracy_block,
        "inter_engine_agreement": agreement_block,
        "consistency": consistency_block,
        "efficiency": efficiency_block,
        "honest_reporting_notes": [
            "Topic accuracy is measured against JEL codes — a partial, noisy proxy, not ground truth.",
            "Inter-engine agreement is not a measure of correctness; both engines can be wrong together.",
            "LLM APIs at temperature=0 are not bit-reproducible across time.",
            "topic_confidence is self-reported by the LLM and known to be poorly calibrated.",
        ],
    }

    out_path = REPORTS_DIR / "comparison.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    typer.echo(f"Wrote {out_path}")
