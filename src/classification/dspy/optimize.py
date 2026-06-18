"""DSPy MIPROv2 optimization runner.

Uses ONLY the NBER train + dev splits (the test split is held out for final
reporting per §7.1). The "ground truth" is the unambiguous-JEL primary topic
(§5.3). Saves the compiled program to data/dspy_compiled_program.json.
"""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import UTC, datetime

import dspy
import polars as pl
import typer

from src.classification.dspy.engine import DEFAULT_PROGRAM_PATH, _get, configure_dspy_lm
from src.classification.dspy.metric import topic_metric
from src.classification.dspy.signature import ClassifyEconomicText
from src.evaluation.splits import build_splits, load_splits
from src.utils.config import DATA_DIR, load_pipeline_config, load_taxonomy
from src.utils.cost import (
    CostCapExceeded,
    RunStats,
    TokenUsage,
    append_run_log,
    cost_for_usage,
    enforce_caps,
)

log = logging.getLogger(__name__)


def _build_examples(split_filter: tuple[str, ...]) -> list[dspy.Example]:
    splits = load_splits()
    docs = pl.read_parquet(DATA_DIR / "processed" / "nber_documents.parquet")
    docs = docs.join(splits, on="doc_id", how="inner")
    docs = docs.filter(pl.col("split").is_in(list(split_filter)))

    out: list[dspy.Example] = []
    for r in docs.iter_rows(named=True):
        ex = dspy.Example(
            source="nber",
            date=r["date"].isoformat() if hasattr(r["date"], "isoformat") else str(r["date"]),
            title=r["title"],
            cleaned_text=r["cleaned_text"],
            expected_primary_topic=r["jel_topic"],
            expected_secondary_topics=[],  # JEL-implied secondary not used (single-topic rule)
        ).with_inputs("source", "date", "title", "cleaned_text")
        out.append(ex)
    return out


def _balance_train_examples(
    examples: list[dspy.Example], *, target_per_topic: int = 10, seed: int = 42
) -> list[dspy.Example]:
    """Cap the train set to a balanced sample per topic to keep optimization
    cost bounded and avoid the labor_markets / 40% skew biasing demos.
    """
    rng = random.Random(seed)
    by_topic: dict[str, list[dspy.Example]] = {}
    for ex in examples:
        by_topic.setdefault(ex.expected_primary_topic, []).append(ex)
    balanced: list[dspy.Example] = []
    for _topic, exs in by_topic.items():
        rng.shuffle(exs)
        balanced.extend(exs[:target_per_topic])
    rng.shuffle(balanced)
    return balanced


def run_optimize(*, override_cost_cap: bool = False) -> None:
    cfg = load_pipeline_config()
    tax_v = load_taxonomy()["taxonomy_version"]

    # Make sure splits exist (build if missing).
    try:
        load_splits()
    except FileNotFoundError:
        build_splits()

    train_examples = _build_examples(("train",))
    dev_examples = _build_examples(("dev",))

    typer.echo(f"Train pool: {len(train_examples)} unambiguous papers")
    typer.echo(f"Dev pool:   {len(dev_examples)} unambiguous papers")

    train_target = int(cfg["classification"]["dspy"].get("training_set_size", 100))
    target_per_topic = max(1, train_target // 10)  # 10 topics
    train_examples = _balance_train_examples(
        train_examples, target_per_topic=target_per_topic, seed=cfg["splits"]["random_seed"]
    )
    typer.echo(f"Balanced train set: {len(train_examples)} examples ({target_per_topic}/topic)")

    # Cost guardrail. MIPROv2 will run roughly:
    #   num_candidates * dev_size + bootstrap_calls
    # We can't know the exact number ahead of time, so estimate ~$25.
    estimated_cost = 25.0
    typer.echo(f"Estimated optimization cost: ~${estimated_cost:.2f}")
    try:
        enforce_caps(estimated_cost, override=override_cost_cap)
    except CostCapExceeded as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None

    lm = configure_dspy_lm()
    student = dspy.ChainOfThought(ClassifyEconomicText)

    from dspy.teleprompt import MIPROv2

    teleprompter = MIPROv2(
        metric=topic_metric,
        prompt_model=lm,
        task_model=lm,
        # auto=None lets us set num_candidates/num_trials explicitly for cost control;
        # "light" mode would pick its own values.
        auto=None,
        num_candidates=6,
        init_temperature=0.7,
        max_bootstrapped_demos=4,
        max_labeled_demos=4,
        verbose=True,
    )

    typer.echo("Running MIPROv2 (this can take ~10-20 minutes; logs follow)...")
    started_at = datetime.now(UTC).isoformat()
    history_before = len(lm.history) if hasattr(lm, "history") else 0
    # num_trials must be explicit when auto=None.
    compiled = teleprompter.compile(
        student=student,
        trainset=train_examples,
        valset=dev_examples,
        num_trials=8,
        requires_permission_to_run=False,
    )

    DEFAULT_PROGRAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    compiled.save(str(DEFAULT_PROGRAM_PATH))
    typer.echo(f"Saved compiled program to {DEFAULT_PROGRAM_PATH}")

    # Tally usage across the whole optimization pass. Both `usage` and
    # `prompt_tokens_details` may be Pydantic-wrapped objects in LiteLLM, so
    # use the dict-or-attribute helper.
    usage = TokenUsage()
    if hasattr(lm, "history"):
        for entry in lm.history[history_before:]:
            u = entry.get("usage") or {}
            usage.input_tokens += int(_get(u, "prompt_tokens", 0))
            usage.output_tokens += int(_get(u, "completion_tokens", 0))
            details = _get(u, "prompt_tokens_details", None)
            cached_now = int(_get(details, "cached_tokens", 0)) if details is not None else 0
            usage.cache_read_tokens += cached_now
            usage.cache_creation_tokens += int(_get(u, "cache_creation_input_tokens", 0))
            # Don't double-count cached tokens — LiteLLM includes them in prompt_tokens.
            if cached_now > 0:
                usage.input_tokens = max(0, usage.input_tokens - cached_now)

    cost = cost_for_usage(usage, cfg["classification"]["model"])
    stats = RunStats(
        run_id=uuid.uuid4().hex[:12],
        engine="dspy_optimize",
        source="nber",
        model=cfg["classification"]["model"],
        prompt_version="optimize",
        taxonomy_version=tax_v,
        started_at=started_at,
    )
    stats.tokens = usage
    stats.cost_usd = cost
    stats.docs_processed = len(train_examples) + len(dev_examples)
    append_run_log(stats)
    typer.echo(f"Optimization done: input={usage.input_tokens} output={usage.output_tokens} cost=${cost:.2f}")

    # Audit: persist the example counts so we can later verify the test split
    # was never seen by the optimizer.
    audit = DATA_DIR / "splits" / "optimize_seen.json"
    with audit.open("w") as f:
        json.dump({"seen_count_via_examples": len(train_examples) + len(dev_examples)}, f)
