"""Runtime guardrails for LLM input and output.

The helpers here centralize four concerns shared by every agent:

* sanitizing untrusted ingested text before it is interpolated into a prompt
  (prompt-injection mitigation);
* validating model output against a Pydantic schema, failing loudly in strict
  mode and degrading to defaults otherwise;
* detecting refusals/empty completions so a caller can retry or fall back;
* keeping only grounded resource names so the model cannot invent datasets,
  benchmarks, or frameworks that were never supplied.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Iterable, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_INGESTED_CHARS = 4000

_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?(the\s+)?(previous|above|prior)\s+instructions"),
    re.compile(r"(?i)disregard\s+(the\s+)?(previous|above|prior)"),
    re.compile(r"(?i)you\s+are\s+now\s+"),
    re.compile(r"(?i)\bsystem\s+prompt\b"),
    re.compile(r"(?i)\bdeveloper\s+message\b"),
]
_ROLE_MARKER = re.compile(r"(?im)^\s*(system|assistant|user|tool)\s*:\s*")


class GuardrailError(ValueError):
    """Raised when output fails schema validation while strict mode is enabled."""


def strict_mode() -> bool:
    """Return whether guardrails should hard-fail on invalid output.

    Returns:
        ``True`` when the ``GUARDRAILS_STRICT`` environment variable is ``"1"``.
    """
    return os.environ.get("GUARDRAILS_STRICT", "0") == "1"


def sanitize_ingested_text(
    text: str | None, *, max_chars: int = DEFAULT_MAX_INGESTED_CHARS
) -> str:
    """Neutralize prompt-injection patterns in untrusted text.

    Args:
        text: Raw ingested text (for example a paper abstract or quote).
        max_chars: Maximum length of the returned string.

    Returns:
        The sanitized text with injection phrases and role markers removed and
        the length capped to ``max_chars``; an empty string when ``text`` is
        falsy.
    """
    if not text:
        return ""
    cleaned = _ROLE_MARKER.sub("", text)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[redacted]", cleaned)
    return cleaned.strip()[:max_chars]


def validate_output(model_cls: type[T], parsed: dict[str, Any]) -> T:
    """Validate parsed LLM output against a Pydantic schema.

    Args:
        model_cls: The Pydantic model describing the expected contract.
        parsed: The raw dictionary decoded from the model response.

    Returns:
        A validated model instance; a default instance when validation fails and
        strict mode is disabled.

    Raises:
        GuardrailError: If validation fails and strict mode is enabled.
    """
    try:
        return model_cls.model_validate(parsed)
    except ValidationError as exc:
        if strict_mode():
            raise GuardrailError(
                f"{model_cls.__name__} validation failed: {exc}"
            ) from exc
        log.warning(
            "guardrail: %s validation failed, falling back to defaults: %s",
            model_cls.__name__,
            exc,
        )
        return model_cls()


def refusal_detected(text: str | None) -> bool:
    """Return whether a completion looks like a refusal or empty answer.

    Args:
        text: The model's free-text answer.

    Returns:
        ``True`` when the text is empty or matches a known refusal phrase.
    """
    if not text or not text.strip():
        return True
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in ("i cannot", "i can't", "i am unable", "as an ai")
    )


def filter_grounded(names: Iterable[str], allowed: Iterable[str]) -> list[str]:
    """Keep only names that appear in the allowed (grounded) set.

    Args:
        names: Candidate names produced by the model.
        allowed: Names that were actually supplied as context.

    Returns:
        The subset of ``names`` present in ``allowed`` (case-insensitive),
        preserving input order and dropping duplicates.
    """
    allowed_lower = {a.strip().lower() for a in allowed if a}
    seen: set[str] = set()
    grounded: list[str] = []
    for name in names:
        key = (name or "").strip().lower()
        if key and key in allowed_lower and key not in seen:
            seen.add(key)
            grounded.append(name)
    return grounded


def env_max_tokens(var_name: str) -> int | None:
    """Read an integer max-token budget from the environment.

    Args:
        var_name: Environment variable name to read.

    Returns:
        The parsed positive integer, or ``None`` when unset, empty, ``"0"``, or
        not a valid integer.
    """
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None
