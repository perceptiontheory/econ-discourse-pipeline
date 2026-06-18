"""Robust JSON extraction from LLM responses."""

from __future__ import annotations

import json
import re

# Strip <thinking>...</thinking> blocks (single or multiple).
_THINKING = re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)
# Match the outermost JSON object. We rely on the prompt asking for JSON only
# after the thinking block, so a non-greedy match anchored at the first `{`
# usually works. But objects can contain nested braces, so we need a balanced
# match — implemented procedurally below.


def _extract_balanced_json(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_classification_json(text: str) -> dict:
    """Extract a JSON object from a model response. Tolerates code fences and
    a leading <thinking> block. Raises ValueError on failure.
    """
    body = _THINKING.sub("", text).strip()
    # Strip ```json fences if present
    if "```" in body:
        # Find first ``` fence and grab content until closing ```
        fence_match = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL)
        if fence_match:
            body = fence_match.group(1).strip()
    blob = _extract_balanced_json(body)
    if blob is None:
        raise ValueError(f"no JSON object found in response: {text[:200]!r}")
    try:
        return json.loads(blob)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parse failed: {e}; blob={blob[:200]!r}") from e
