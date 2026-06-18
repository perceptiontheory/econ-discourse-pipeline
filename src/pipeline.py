"""CLI entrypoint for the pipeline.

Subcommands (Phase 0 stubs; implemented across phases):
  ingest                 download + parse + normalize sources
  classify --engine X    run classification engine on both sources
  optimize               compile DSPy program (MIPROv2)
  evaluate               compute metrics, write reports/comparison.json
  status                 show ingest/classification/cost status

All commands run via `uv run python -m src.pipeline <cmd>`.
"""

from __future__ import annotations

import os
from typing import Annotated

import typer
from dotenv import load_dotenv

load_dotenv()

app = typer.Typer(
    add_completion=False,
    help="econ-discourse-pipeline CLI — DSPy vs hand-crafted prompt comparison",
    no_args_is_help=True,
)


@app.command()
def status() -> None:
    """Show ingest counts, classified counts, and cumulative API spend."""
    from src.utils.config import DATA_DIR
    from src.utils.cost import cumulative_spend

    typer.echo(f"Cumulative API spend (runs.jsonl): ${cumulative_spend():.4f}")

    processed = DATA_DIR / "processed"
    classified = DATA_DIR / "classified"
    for label, p in [("processed", processed), ("classified", classified)]:
        if not p.exists():
            typer.echo(f"  {label}: (missing)")
            continue
        files = sorted(p.glob("*.parquet"))
        if not files:
            typer.echo(f"  {label}: (empty)")
            continue
        for f in files:
            typer.echo(f"  {label}/{f.name}")


@app.command()
def ingest(
    source: Annotated[str, typer.Option(help="'nber', 'bis', or 'all'")] = "all",
    skip_download: Annotated[
        bool, typer.Option(help="Use existing data/raw/* without re-downloading")
    ] = False,
) -> None:
    """Download + parse + normalize. Writes data/processed/{nber,bis}_documents.parquet."""
    from src.ingestion.runner import run_ingest

    run_ingest(source=source, skip_download=skip_download)


@app.command()
def classify(
    engine: Annotated[str, typer.Option(help="'baseline' | 'dspy'")] = "baseline",
    source: Annotated[str, typer.Option(help="'nber', 'bis', or 'all'")] = "all",
    sample: Annotated[int | None, typer.Option(help="Classify only N random docs")] = None,
    dry_run: Annotated[
        bool, typer.Option(help="Estimate cost without calling the API")
    ] = False,
    max_cost: Annotated[
        float | None, typer.Option(help="Refuse to start if estimate exceeds this USD")
    ] = None,
    override_cost_cap: Annotated[
        bool, typer.Option(help="Override the hard cost cap")
    ] = False,
    seed: Annotated[int, typer.Option(help="Seed for sample selection")] = 42,
) -> None:
    """Run a classification engine over preprocessed documents."""
    from src.classification.runner import run_classify

    run_classify(
        engine=engine,
        source=source,
        sample=sample,
        dry_run=dry_run,
        max_cost=max_cost,
        override_cost_cap=override_cost_cap,
        seed=seed,
    )


@app.command()
def optimize(
    override_cost_cap: Annotated[
        bool, typer.Option(help="Override the hard cost cap")
    ] = False,
) -> None:
    """Compile the DSPy program. Saves to data/dspy_compiled_program.json."""
    from src.classification.dspy.optimize import run_optimize

    run_optimize(override_cost_cap=override_cost_cap)


@app.command()
def evaluate(
    consistency: Annotated[
        bool, typer.Option(help="Run the consistency repeat-eval (3x100x2x2)")
    ] = True,
    override_cost_cap: Annotated[
        bool, typer.Option(help="Override the hard cost cap")
    ] = False,
) -> None:
    """Compute all metrics and write reports/comparison.json."""
    from src.evaluation.runner import run_evaluate

    run_evaluate(consistency=consistency, override_cost_cap=override_cost_cap)


@app.command()
def splits() -> None:
    """Construct/refresh the NBER train/dev/test split (deterministic)."""
    from src.evaluation.splits import build_splits

    build_splits()


def _check_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        typer.echo("ANTHROPIC_API_KEY not set (.env or environment).", err=True)
        raise typer.Exit(2)


@app.callback()
def _root(ctx: typer.Context) -> None:
    # Don't require API key for status/ingest/dry-runs.
    pass


if __name__ == "__main__":
    app()
