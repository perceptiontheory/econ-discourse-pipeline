"""Baseline classification engine — hand-crafted prompt over Anthropic API."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime
from typing import Any

import yaml
from anthropic import Anthropic, APIStatusError, RateLimitError
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.classification.base import ClassificationEngine
from src.classification.parsing import parse_classification_json
from src.classification.schemas import ClassificationOutput, ClassifiedDocument
from src.ingestion.schemas import RawDocument
from src.utils.config import REPO_ROOT, load_pipeline_config, load_taxonomy
from src.utils.cost import TokenUsage, cost_for_usage

log = logging.getLogger(__name__)


def _load_prompt(version: str) -> dict[str, Any]:
    path = REPO_ROOT / "src" / "classification" / "baseline" / "prompts" / f"{version.replace('.', '_')}.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_RETRYABLE_API = retry_if_exception_type((RateLimitError, APIStatusError))


class BaselineEngine(ClassificationEngine):
    def __init__(
        self,
        *,
        prompt_version: str | None = None,
        model: str | None = None,
        client: Anthropic | None = None,
    ) -> None:
        cfg = load_pipeline_config()
        self._model = model or cfg["classification"]["model"]
        self._prompt_version = prompt_version or cfg["classification"]["baseline"]["prompt_version"]
        self._prompt = _load_prompt(self._prompt_version)
        self._taxonomy_version = load_taxonomy()["taxonomy_version"]
        self._client = client or Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self._max_retries_on_parse = int(cfg["classification"]["max_retries"])
        self._temperature = float(cfg["classification"]["temperature"])
        self._caching_enabled = bool(cfg["classification"]["prompt_caching"])

    @property
    def engine_name(self) -> str:
        return "baseline"

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    @property
    def model(self) -> str:
        return self._model

    def _build_messages(self, doc: RawDocument) -> list[dict[str, Any]]:
        user_text = self._prompt["user"].format(
            source=doc.source,
            date=doc.date.isoformat(),
            title=doc.title,
            cleaned_text=doc.cleaned_text,
        )
        return [{"role": "user", "content": user_text}]

    def _system_blocks(self) -> list[dict[str, Any]]:
        block: dict[str, Any] = {"type": "text", "text": self._prompt["system"]}
        if self._caching_enabled:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    @retry(
        retry=_RETRYABLE_API,
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _call_api(self, system: list[dict], messages: list[dict]) -> Any:
        return self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            temperature=self._temperature,
            system=system,
            messages=messages,
        )

    def classify(self, doc: RawDocument) -> ClassifiedDocument:
        system = self._system_blocks()
        messages = self._build_messages(doc)
        started = time.perf_counter()
        usage = TokenUsage()
        raw_response_text: str | None = None
        last_error: str | None = None
        parsed: ClassificationOutput | None = None

        attempts = 1 + self._max_retries_on_parse
        for attempt in range(attempts):
            try:
                resp = self._call_api(system, messages)
            except Exception as e:  # noqa: BLE001 — engine never raises
                last_error = f"api_error: {type(e).__name__}: {e}"
                cost = 0.0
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
                    error_message=last_error,
                    raw_response=None,
                    tokens_used=0,
                    latency_ms=latency_ms,
                    cost_usd=cost,
                )

            # Accumulate usage across attempts.
            u = resp.usage
            usage.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
            usage.output_tokens += int(getattr(u, "output_tokens", 0) or 0)
            usage.cache_creation_tokens += int(getattr(u, "cache_creation_input_tokens", 0) or 0)
            usage.cache_read_tokens += int(getattr(u, "cache_read_input_tokens", 0) or 0)

            raw_response_text = "".join(
                getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
            )
            try:
                parsed_dict = parse_classification_json(raw_response_text)
                parsed = ClassificationOutput.model_validate(parsed_dict)
                last_error = None
                break
            except (ValueError, ValidationError) as e:
                last_error = f"parse_failed: {e}"
                if attempt < attempts - 1:
                    # Add a strong corrective user message and retry.
                    messages = messages + [
                        {"role": "assistant", "content": raw_response_text or ""},
                        {
                            "role": "user",
                            "content": (
                                "That was not valid. Output ONLY a single JSON object "
                                "matching the schema, with no surrounding prose, no "
                                "<thinking> tags, and no code fences."
                            ),
                        },
                    ]
                    continue

        latency_ms = int((time.perf_counter() - started) * 1000)
        cost = cost_for_usage(usage, self._model)

        if parsed is None:
            return ClassifiedDocument(
                doc_id=doc.doc_id,
                doc_hash=doc.doc_hash,
                engine=self.engine_name,
                model=self._model,
                prompt_version=self._prompt_version,
                taxonomy_version=self._taxonomy_version,
                classified_at=datetime.now(UTC),
                classification_status="parse_failed",
                error_message=last_error,
                raw_response=raw_response_text,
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
            error_message=None,
            raw_response=None,
            primary_topic=parsed.primary_topic,
            secondary_topics=parsed.secondary_topics,
            topic_confidence=parsed.topic_confidence,
            ai_relevance_score=parsed.ai_relevance_score,
            ai_framing=parsed.ai_framing,
            ai_subtopics=parsed.ai_subtopics,
            tokens_used=usage.total(),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
        )
