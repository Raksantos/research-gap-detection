from __future__ import annotations

import json
from typing import Any

from agents.llm import LLMGateway


class LiteLLMRecorder:
    """Drop-in for ``litellm.completion``: serves canned JSON payloads in order
    and records the kwargs of every call so tests can assert on the prompt."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._contents = [json.dumps(p) for p in payloads]
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self._contents.pop(0)}}]}


def make_gateway(
    payloads: list[dict[str, Any]], *, prompt_version: str = "test"
) -> tuple[LLMGateway, LiteLLMRecorder]:
    """Build an LLMGateway whose LLM calls are served by a recorder.

    Uses ``provider="openai"`` so the gateway routes through ``completion_fn``
    (the recorder) instead of the Ollama httpx path — no network, no Ollama.
    """
    recorder = LiteLLMRecorder(payloads)
    gw = LLMGateway(
        provider="openai",
        model="test-model",
        prompt_version=prompt_version,
        completion_fn=recorder,
    )
    return gw, recorder
