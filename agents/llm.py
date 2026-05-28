from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Callable

import litellm
from tenacity import retry, stop_after_attempt, wait_exponential

from gaps.models import LLMResponseCache
from gaps.services.llm_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    OllamaClient,
)


log = logging.getLogger(__name__)


DEFAULT_PROVIDER = "ollama"
DEFAULT_PROMPT_VERSION = "agents-v1"


CompletionFn = Callable[..., Any]


class LLMGateway:
    """Provider-agnostic façade used by the multi-agent stack.

    ``provider="ollama"`` (default) delegates to the existing :class:`OllamaClient`
    so pipelines and tests that rely on its httpx transport hook keep working
    untouched. Any other provider routes through :func:`litellm.completion`,
    with cache hits short-circuiting on the same :class:`LLMResponseCache`
    table that backs the Ollama path.

    Cache keys include the provider so two providers sharing a model name
    cannot pollute each other's responses.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        *,
        agent_model: str | None = None,
        ollama_client: OllamaClient | None = None,
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.provider = (
            provider or os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER)
        ).lower()
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        # Tool-using agent nodes use a stronger/tool-tuned model; narrow JSON
        # tasks keep `self.model`. Falls back to `self.model` when unset.
        self.agent_model = (
            agent_model or os.environ.get("LLM_AGENT_MODEL") or self.model
        )
        self.prompt_version = prompt_version
        self._ollama = ollama_client
        self._completion = completion_fn or litellm.completion

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        if self.provider == "ollama":
            ollama = self._build_ollama()
            return ollama.chat_json(
                kind=kind, system=system, user=user, force_refresh=force_refresh
            )

        key = self._cache_key(kind, f"{system}\n\n{user}")
        if not force_refresh:
            entry = LLMResponseCache.objects.filter(key=key).first()
            if entry is not None:
                return entry.response, True
        parsed = self._call_litellm(system, user)
        LLMResponseCache.objects.update_or_create(
            key=key,
            defaults={
                "prompt_version": self.prompt_version,
                "response": parsed,
            },
        )
        return parsed, False

    def build_agent_chat_model(self, *, model: str | None = None) -> Any:
        """Return a LangChain `ChatLiteLLM` for tool-using agent nodes.

        Uses the agent model (`LLM_AGENT_MODEL`). For the Ollama path the lab
        proxy needs `api_base` + the `X-API-Key` header so LiteLLM routes tool
        calls correctly.

        TODO (deferred to B2b): verify tool-calling actually works against the
        lab Ollama proxy — the agent model string must carry the LiteLLM
        provider prefix (e.g. ``ollama_chat/llama3.1:8b``).
        """
        from langchain_litellm import ChatLiteLLM

        agent_model = model or self.agent_model
        kwargs: dict[str, Any] = {"model": agent_model}
        if agent_model.startswith("ollama"):
            base_url = os.environ.get("OLLAMA_BASE_URL")
            if base_url:
                kwargs["api_base"] = base_url
            api_key = os.environ.get("OLLAMA_API_KEY")
            if api_key:
                kwargs["extra_headers"] = {"X-API-Key": api_key}
        return ChatLiteLLM(**kwargs)

    def _build_ollama(self) -> OllamaClient:
        if self._ollama is None:
            api_key = os.environ.get("OLLAMA_API_KEY")
            self._ollama = OllamaClient(
                base_url=os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
                model=self.model,
                timeout_seconds=float(
                    os.environ.get(
                        "OLLAMA_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
                    )
                ),
                prompt_version=self.prompt_version,
                headers={"X-API-Key": api_key} if api_key else None,
            )
        return self._ollama

    def _cache_key(self, kind: str, payload: str) -> str:
        h = hashlib.sha256()
        for part in (
            self.provider,
            self.model,
            self.prompt_version,
            kind,
            payload,
        ):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def _call_litellm(self, system: str, user: str) -> dict[str, Any]:
        content = self._litellm_completion(system, user)
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LiteLLM returned non-JSON content: {content[:200]!r}"
            ) from exc

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _litellm_completion(self, system: str, user: str) -> str:
        resp = self._completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )
        return resp["choices"][0]["message"]["content"]
