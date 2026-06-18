"""Token + cost accounting and run-level provenance log (§12).

Every classification call records into `data/classified/runs.jsonl`. Cumulative
spend is aggregated from that file before any new run; the soft cap warns and
the hard cap refuses to start without `--override-cost-cap`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock

from src.utils.config import DATA_DIR, load_pipeline_config

RUNS_LOG = DATA_DIR / "classified" / "runs.jsonl"


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0

    def total(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_tokens
            + self.cache_read_tokens
        )


def cost_for_usage(usage: TokenUsage, model: str) -> float:
    """Compute USD cost from token usage using config pricing."""
    pricing = load_pipeline_config()["pricing"][model]
    return (
        usage.input_tokens * pricing["input"]
        + usage.output_tokens * pricing["output"]
        + usage.cache_creation_tokens * pricing["cache_write"]
        + usage.cache_read_tokens * pricing["cache_read"]
    ) / 1_000_000.0


@dataclass
class RunStats:
    """Accumulator for a single run (one engine x one source, or one optimization)."""

    run_id: str
    engine: str
    source: str
    model: str
    prompt_version: str
    taxonomy_version: str
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    docs_processed: int = 0
    docs_cached: int = 0
    docs_failed: int = 0
    tokens: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    _lock: Lock = field(default_factory=Lock, repr=False)

    def add_call(self, usage: TokenUsage, cost: float, *, failed: bool = False) -> None:
        with self._lock:
            self.tokens.input_tokens += usage.input_tokens
            self.tokens.output_tokens += usage.output_tokens
            self.tokens.cache_creation_tokens += usage.cache_creation_tokens
            self.tokens.cache_read_tokens += usage.cache_read_tokens
            self.cost_usd += cost
            self.docs_processed += 1
            if failed:
                self.docs_failed += 1

    def add_cached(self) -> None:
        with self._lock:
            self.docs_cached += 1

    def to_log_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "engine": self.engine,
            "source": self.source,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "taxonomy_version": self.taxonomy_version,
            "started_at": self.started_at,
            "ended_at": datetime.now(UTC).isoformat(),
            "docs_processed": self.docs_processed,
            "docs_cached": self.docs_cached,
            "docs_failed": self.docs_failed,
            "input_tokens": self.tokens.input_tokens,
            "output_tokens": self.tokens.output_tokens,
            "cache_creation_tokens": self.tokens.cache_creation_tokens,
            "cache_read_tokens": self.tokens.cache_read_tokens,
            "cost_usd": round(self.cost_usd, 4),
        }


def append_run_log(stats: RunStats) -> None:
    RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUNS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(stats.to_log_dict()) + "\n")


def cumulative_spend() -> float:
    if not RUNS_LOG.exists():
        return 0.0
    total = 0.0
    with RUNS_LOG.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += float(rec.get("cost_usd", 0.0))
    return total


class CostCapExceeded(RuntimeError):
    pass


def enforce_caps(estimated_cost: float, *, override: bool = False) -> tuple[float, float]:
    """Check cumulative + estimated against caps.

    Returns (current_spend, projected_total). Raises CostCapExceeded if the
    projection crosses the hard cap and `override` is False.
    """
    cfg = load_pipeline_config()["cost_controls"]
    soft = float(cfg["soft_cap_usd"])
    hard = float(cfg["hard_cap_usd"])
    current = cumulative_spend()
    projected = current + estimated_cost
    if projected > hard and not override:
        raise CostCapExceeded(
            f"Projected total ${projected:.2f} exceeds hard cap ${hard:.2f}. "
            f"Current spend: ${current:.2f}. Pass --override-cost-cap to proceed."
        )
    if projected > soft:
        # warning printed by caller (so it can format nicely)
        pass
    return current, projected
