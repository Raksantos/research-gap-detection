"""Provider-agnostic LLM gateway.

A single JSON-mode entry point shared by every agent and pipeline. It is backed
by LiteLLM, so it works with any supported provider: set ``LLM_MODEL`` to a
LiteLLM model id and supply the matching API key in the environment.

Examples:
    - OpenAI: ``LLM_MODEL=gpt-4o-mini`` + ``OPENAI_API_KEY``
    - Anthropic: ``LLM_MODEL=claude-3-5-haiku-latest`` + ``ANTHROPIC_API_KEY``
    - Google: ``LLM_MODEL=gemini/gemini-1.5-flash`` + ``GEMINI_API_KEY``
    - Self-hosted / local OpenAI-compatible server (Ollama, vLLM, LM Studio, ...):
      ``LLM_MODEL=openai/<served-model>`` + ``LLM_API_BASE=<server-url>``

There are no baked-in defaults: ``LLM_MODEL`` must be configured. Responses are
cached in :class:`~gaps.models.LLMResponseCache` (keyed by model, so two
providers cannot collide) and support optional output-schema validation and
token caps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Callable

import litellm
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.guardrails import env_max_tokens, validate_output
from gaps.models import LLMResponseCache

log = logging.getLogger(__name__)


DEFAULT_PROMPT_VERSION = "agents-v1"

LLM_MODEL_ENV = "LLM_MODEL"
LLM_API_BASE_ENV = "LLM_API_BASE"
LLM_MAX_TOKENS_ENV = "LLM_MAX_TOKENS"
LLM_TIMEOUT_ENV = "LLM_TIMEOUT_SECONDS"


CompletionFn = Callable[..., Any]


class LLMGateway:
    """Provider-agnostic LLM client backed by LiteLLM.

    Configure the model with ``LLM_MODEL`` (a LiteLLM model id) and the provider
    credentials via the environment; LiteLLM resolves them. For a self-hosted or
    local OpenAI-compatible server, set ``LLM_API_BASE`` to its URL. Every call
    runs in JSON mode and is cached in :class:`~gaps.models.LLMResponseCache`.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.model = model or os.environ.get(LLM_MODEL_ENV) or ""
        if not self.model:
            raise ValueError(
                "LLM_MODEL is not configured. Set LLM_MODEL to a LiteLLM model id "
                "(e.g. gpt-4o-mini, claude-3-5-haiku-latest, or openai/<name> with "
                "LLM_API_BASE for a self-hosted server)."
            )
        self.prompt_version = prompt_version
        self._completion = completion_fn or litellm.completion
        self.usage: dict[str, float] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }

    @property
    def base_url(self) -> str:
        """Base URL of a self-hosted/local model server, or ``""`` when unset."""
        return os.environ.get(LLM_API_BASE_ENV, "")

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        schema: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Run a JSON-mode prompt, caching the result and optionally validating it.

        Args:
            kind: A short tag identifying the prompt family for caching.
            system: The system prompt.
            user: The user prompt.
            schema: Optional Pydantic model; when set, the result is validated and
                normalized (defaults filled, unknown keys dropped).
            max_tokens: Optional generation cap; defaults to ``LLM_MAX_TOKENS``.
            force_refresh: When ``True``, bypass the cache and re-query.

        Returns:
            A ``(parsed_response, cached)`` tuple.

        Raises:
            ValueError: If the model returns content that is not valid JSON.
            agents.guardrails.GuardrailError: If validation fails in strict mode.
        """
        effective_max = (
            max_tokens if max_tokens is not None else env_max_tokens(LLM_MAX_TOKENS_ENV)
        )
        key = self._cache_key(kind, f"{system}\n\n{user}")
        cached = False
        parsed: dict[str, Any] | None = None
        if not force_refresh:
            entry = LLMResponseCache.objects.filter(key=key).first()
            if entry is not None:
                parsed, cached = entry.response, True
        if parsed is None:
            parsed = self._call(system, user, effective_max)
            LLMResponseCache.objects.update_or_create(
                key=key,
                defaults={"prompt_version": self.prompt_version, "response": parsed},
            )
        if schema is not None:
            parsed = validate_output(schema, parsed).model_dump()
        return parsed, cached

    def _cache_key(self, kind: str, payload: str) -> str:
        """Compute a model-scoped SHA-256 cache key."""
        h = hashlib.sha256()
        for part in (self.model, self.prompt_version, kind, payload):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def _call(self, system: str, user: str, max_tokens: int | None) -> dict[str, Any]:
        """Complete a prompt and decode its JSON body.

        Args:
            system: The system prompt.
            user: The user prompt.
            max_tokens: Optional generation cap.

        Returns:
            The parsed JSON object.

        Raises:
            ValueError: If the completion content is not valid JSON.
        """
        resp = self._complete(system, user, max_tokens)
        self._account(resp)
        content = resp["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LLM returned non-JSON content: {content[:200]!r}"
            ) from exc

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _complete(self, system: str, user: str, max_tokens: int | None) -> Any:
        """Perform a single completion and return the raw response.

        Retries transient failures with exponential backoff before propagating so
        the caller can fail the job.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        base_url = self.base_url
        if base_url:
            kwargs["api_base"] = base_url
        timeout = os.environ.get(LLM_TIMEOUT_ENV)
        if timeout:
            kwargs["timeout"] = float(timeout)
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return self._completion(**kwargs)

    def _account(self, resp: Any) -> None:
        """Accumulate token usage and estimated cost from a completion response.

        Best-effort and never raises: providers and the test fakes may omit usage
        or be unknown to the cost table, in which case the missing parts count as
        zero so a real call is still tallied.
        """
        try:
            usage = getattr(resp, "usage", None)
            if usage is None and hasattr(resp, "get"):
                usage = resp.get("usage")
            if hasattr(usage, "model_dump"):
                usage = usage.model_dump()
            usage = usage if isinstance(usage, dict) else {}
            prompt = int(usage.get("prompt_tokens", 0) or 0)
            completion = int(usage.get("completion_tokens", 0) or 0)
            total = int(usage.get("total_tokens", 0) or (prompt + completion))
        except Exception:
            prompt = completion = total = 0
        cost = 0.0
        try:
            cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
        except Exception:
            cost = 0.0
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += prompt
        self.usage["completion_tokens"] += completion
        self.usage["total_tokens"] += total
        self.usage["cost_usd"] = round(self.usage["cost_usd"] + cost, 6)


def build_gateway(
    model: str | None = None, *, prompt_version: str | None = None
) -> LLMGateway:
    """Build an :class:`LLMGateway` from the environment.

    Args:
        model: Explicit LiteLLM model id; falls back to ``LLM_MODEL``.
        prompt_version: Cache namespace; falls back to the gateway default.

    Returns:
        A configured :class:`LLMGateway`.

    Raises:
        ValueError: If no model is given and ``LLM_MODEL`` is unset.
    """
    return LLMGateway(
        model=model or None,
        prompt_version=prompt_version or DEFAULT_PROMPT_VERSION,
    )
