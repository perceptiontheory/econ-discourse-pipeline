"""DSPy classification engine — wraps the compiled MIPROv2 program."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import dspy

from src.classification.base import ClassificationEngine
from src.classification.dspy.signature import (
    AI_FRAMINGS,
    AI_SUBTOPICS,
    TOPIC_KEYS,
    ClassifyEconomicText,
)
from src.classification.schemas import ClassifiedDocument
from src.ingestion.schemas import RawDocument
from src.utils.config import REPO_ROOT, load_pipeline_config, load_taxonomy
from src.utils.cost import TokenUsage, cost_for_usage

log = logging.getLogger(__name__)

DEFAULT_PROGRAM_PATH = REPO_ROOT / "data" / "dspy_compiled_program.json"


def _build_lm() -> dspy.LM:
    """Build a fresh DSPy LM. Used per-classify-call so that
    `lm.history` is local to one thread and we can safely extract per-call
    usage without races (see classify())."""
    cfg = load_pipeline_config()
    model = cfg["classification"]["model"]
    return dspy.LM(
        model=f"anthropic/{model}",
        api_key=os.environ["ANTHROPIC_API_KEY"],
        temperature=cfg["classification"]["temperature"],
        max_tokens=1024,
        cache=False,  # we have our own cache; LiteLLM cache adds confusion
    )


def configure_dspy_lm() -> dspy.LM:
    """Configure DSPy with a default LM (used by optimization, single-threaded)."""
    lm = _build_lm()
    dspy.configure(lm=lm)
    return lm


def _get(obj, key: str, default):
    """Read a key from either a dict or an object with that attribute.

    LiteLLM mixes dicts and Pydantic wrappers in `usage`/`prompt_tokens_details`.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default) or default
    return getattr(obj, key, default) or default


def _coerce_topic(value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().lower()
    return v if v in set(TOPIC_KEYS) else None


def _coerce_subtopics(values: list[str] | None) -> list[str]:
    if not values:
        return []
    allow = set(AI_SUBTOPICS)
    return [v.strip() for v in values if v and v.strip() in allow]


def _coerce_secondary(values: list[str] | None, primary: str | None) -> list[str]:
    if not values:
        return []
    allow = set(TOPIC_KEYS)
    out = []
    seen = set()
    for v in values:
        if not v:
            continue
        s = v.strip().lower()
        if s == primary or s in seen or s not in allow:
            continue
        seen.add(s)
        out.append(s)
    return out[:3]


def _coerce_framing(value: str | None, ai_score: float) -> str | None:
    if ai_score <= 0.3:
        return None
    if value is None:
        return "neutral"
    v = value.strip().lower()
    return v if v in set(AI_FRAMINGS) else "neutral"


def _coerce_float(value: object, default: float = 0.0) -> float:
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


class DSPyEngine(ClassificationEngine):
    def __init__(
        self,
        *,
        program_path: Path | None = None,
        prompt_version: str | None = None,
    ) -> None:
        cfg = load_pipeline_config()
        self._model = cfg["classification"]["model"]
        self._taxonomy_version = load_taxonomy()["taxonomy_version"]
        self._lm = configure_dspy_lm()
        self._program_path = program_path or DEFAULT_PROGRAM_PATH
        self._program = self._load_program()
        # prompt_version distinguishes uncompiled CoT from a MIPROv2-compiled
        # program so cache keys can't collide.
        if prompt_version is not None:
            self._prompt_version = prompt_version
        elif self._program_path.exists():
            self._prompt_version = "v1.0.0-miprov2"
        else:
            self._prompt_version = "v1.0.0-uncompiled"

    @property
    def engine_name(self) -> str:
        return "dspy"

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    @property
    def model(self) -> str:
        return self._model

    def _load_program(self) -> dspy.Module:
        module = dspy.ChainOfThought(ClassifyEconomicText)
        if self._program_path.exists():
            module.load(str(self._program_path))
            log.info("Loaded compiled DSPy program from %s", self._program_path)
        else:
            log.warning(
                "No compiled program at %s; using uncompiled ChainOfThought baseline.",
                self._program_path,
            )
        return module

    def classify(self, doc: RawDocument) -> ClassifiedDocument:
        started = time.perf_counter()
        usage = TokenUsage()
        # Use a per-call LM so `lm.history` is local to this thread. Without
        # this, concurrent classify() calls share a single LM and history
        # readout sees calls from other threads (massive double-counting).
        local_lm = _build_lm()
        try:
            with dspy.context(lm=local_lm):
                pred = self._program(
                    source=doc.source,
                    date=doc.date.isoformat(),
                    title=doc.title,
                    cleaned_text=doc.cleaned_text,
                )
            # local_lm.history is solely from this call (which may itself be
            # multiple LiteLLM calls if ChainOfThought retries on parse failure).
            for entry in getattr(local_lm, "history", []) or []:
                u = entry.get("usage") or {}
                usage.input_tokens += int(_get(u, "prompt_tokens", 0))
                usage.output_tokens += int(_get(u, "completion_tokens", 0))
                details = _get(u, "prompt_tokens_details", None)
                cached_now = int(_get(details, "cached_tokens", 0)) if details is not None else 0
                usage.cache_read_tokens += cached_now
                usage.cache_creation_tokens += int(_get(u, "cache_creation_input_tokens", 0))
                # LiteLLM reports prompt_tokens INCLUDING cached_tokens; subtract.
                if cached_now > 0:
                    usage.input_tokens = max(0, usage.input_tokens - cached_now)
        except Exception as e:  # noqa: BLE001
            latency_ms = int((time.perf_counter() - started) * 1000)
            return ClassifiedDocument(
                doc_id=doc.doc_id,
                doc_hash=doc.doc_hash,
                engine=self.engine_name,
                model=self._model,
                prompt_version=self._prompt_version,
                taxonomy_version=self._taxonomy_version,
                classified_at=datetime.now(UTC),
                classification_status="api_error",
                error_message=f"{type(e).__name__}: {e}",
                tokens_used=usage.total(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                latency_ms=latency_ms,
                cost_usd=cost_for_usage(usage, self._model),
            )

        latency_ms = int((time.perf_counter() - started) * 1000)
        cost = cost_for_usage(usage, self._model)

        # DSPy returns a Prediction object with the typed output fields.
        primary = _coerce_topic(getattr(pred, "primary_topic", None))
        ai_score = _coerce_float(getattr(pred, "ai_relevance_score", 0.0))
        framing = _coerce_framing(getattr(pred, "ai_framing", None), ai_score)
        sub = _coerce_subtopics(getattr(pred, "ai_subtopics", []) or [])
        sec = _coerce_secondary(
            getattr(pred, "secondary_topics", []) or [], primary
        )
        conf = _coerce_float(getattr(pred, "topic_confidence", 0.5))

        if primary is None:
            return ClassifiedDocument(
                doc_id=doc.doc_id,
                doc_hash=doc.doc_hash,
                engine=self.engine_name,
                model=self._model,
                prompt_version=self._prompt_version,
                taxonomy_version=self._taxonomy_version,
                classified_at=datetime.now(UTC),
                classification_status="schema_invalid",
                error_message=f"primary_topic not in taxonomy: {getattr(pred, 'primary_topic', None)!r}",
                raw_response=str(pred),
                tokens_used=usage.total(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
            )

        return ClassifiedDocument(
            doc_id=doc.doc_id,
            doc_hash=doc.doc_hash,
            engine=self.engine_name,
            model=self._model,
            prompt_version=self._prompt_version,
            taxonomy_version=self._taxonomy_version,
            classified_at=datetime.now(UTC),
            classification_status="ok",
            primary_topic=primary,
            secondary_topics=sec,
            topic_confidence=conf,
            ai_relevance_score=ai_score,
            ai_framing=framing,
            ai_subtopics=sub if ai_score > 0.3 else [],
            tokens_used=usage.total(),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
        )
