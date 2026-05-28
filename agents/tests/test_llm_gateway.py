from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import patch

import httpx
from django.test import TestCase

from agents.llm import LLMGateway
from gaps.models import LLMResponseCache
from gaps.services.llm_client import OllamaClient


def _ollama_ok(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200, json={"message": {"content": json.dumps(payload)}}
    )


class _HttpRecorder:
    """httpx MockTransport handler that serves a queue of canned responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return self._responses.pop(0)


class _LiteLLMRecorder:
    """Drop-in replacement for ``litellm.completion`` capturing calls."""

    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self._contents.pop(0)}}]}


class LLMGatewayOllamaDelegationTests(TestCase):
    """provider=ollama path must go through OllamaClient untouched and reuse
    the LLMResponseCache it already populates."""

    def test_delegates_and_caches(self):
        recorder = _HttpRecorder([_ollama_ok({"answer": 42})])
        ollama = OllamaClient(
            base_url="http://test:11434",
            model="m1",
            transport=httpx.MockTransport(recorder),
        )
        gw = LLMGateway(provider="ollama", ollama_client=ollama)

        first, cached_a = gw.chat_json(kind="probe", system="sys", user="usr")
        self.assertEqual(first, {"answer": 42})
        self.assertFalse(cached_a)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(LLMResponseCache.objects.count(), 1)

        second, cached_b = gw.chat_json(kind="probe", system="sys", user="usr")
        self.assertEqual(second, {"answer": 42})
        self.assertTrue(cached_b)
        self.assertEqual(recorder.calls, 1)

    def test_force_refresh_bypasses_cache(self):
        recorder = _HttpRecorder(
            [_ollama_ok({"v": 1}), _ollama_ok({"v": 2})]
        )
        ollama = OllamaClient(
            base_url="http://test:11434",
            model="m1",
            transport=httpx.MockTransport(recorder),
        )
        gw = LLMGateway(provider="ollama", ollama_client=ollama)

        gw.chat_json(kind="k", system="s", user="u")
        refreshed, cached = gw.chat_json(
            kind="k", system="s", user="u", force_refresh=True
        )
        self.assertEqual(refreshed, {"v": 2})
        self.assertFalse(cached)
        self.assertEqual(recorder.calls, 2)


class LLMGatewayLiteLLMTests(TestCase):
    def test_calls_litellm_and_caches(self):
        completion = _LiteLLMRecorder([json.dumps({"hello": "world"})])
        gw = LLMGateway(
            provider="openai", model="gpt-4o", completion_fn=completion
        )

        first, cached_a = gw.chat_json(kind="k", system="sys", user="usr")
        self.assertEqual(first, {"hello": "world"})
        self.assertFalse(cached_a)
        self.assertEqual(len(completion.calls), 1)
        sent = completion.calls[0]
        self.assertEqual(sent["model"], "gpt-4o")
        self.assertEqual(
            sent["messages"],
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
            ],
        )
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertEqual(LLMResponseCache.objects.count(), 1)

        second, cached_b = gw.chat_json(kind="k", system="sys", user="usr")
        self.assertEqual(second, {"hello": "world"})
        self.assertTrue(cached_b)
        self.assertEqual(len(completion.calls), 1)

    def test_cache_segregated_by_provider_for_same_model(self):
        ollama_recorder = _HttpRecorder([_ollama_ok({"from": "ollama"})])
        ollama = OllamaClient(
            base_url="http://test:11434",
            model="shared",
            transport=httpx.MockTransport(ollama_recorder),
        )
        litellm_recorder = _LiteLLMRecorder([json.dumps({"from": "openai"})])

        gw_ollama = LLMGateway(provider="ollama", ollama_client=ollama)
        gw_openai = LLMGateway(
            provider="openai", model="shared", completion_fn=litellm_recorder
        )

        gw_ollama.chat_json(kind="k", system="s", user="u")
        gw_openai.chat_json(kind="k", system="s", user="u")

        # Same model name, different provider → two distinct cache rows.
        self.assertEqual(LLMResponseCache.objects.count(), 2)

    def test_non_json_response_raises_valueerror(self):
        completion = _LiteLLMRecorder(["not json"])
        gw = LLMGateway(
            provider="openai", model="gpt-4o", completion_fn=completion
        )
        with self.assertRaises(ValueError):
            gw.chat_json(kind="k", system="s", user="u")

    def test_retries_transient_failures_then_succeeds(self):
        attempts: list[int] = []

        def flaky(**kwargs: Any) -> dict[str, Any]:
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("transient boom")
            return {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}

        gw = LLMGateway(
            provider="openai", model="gpt-4o", completion_fn=flaky
        )
        # Skip tenacity's exponential backoff to keep the test instant.
        with patch("time.sleep"):
            result, cached = gw.chat_json(kind="k", system="s", user="u")
        self.assertEqual(result, {"ok": True})
        self.assertFalse(cached)
        self.assertEqual(len(attempts), 3)


class LLMGatewayConstructionTests(TestCase):
    def test_defaults_come_from_env(self):
        with patch.dict(
            os.environ,
            {"LLM_PROVIDER": "OpenAI", "LLM_MODEL": "gpt-4o-mini"},
        ):
            gw = LLMGateway()
        self.assertEqual(gw.provider, "openai")
        self.assertEqual(gw.model, "gpt-4o-mini")


class OllamaProxyAuthTests(TestCase):
    """An authenticated Ollama proxy (the lab gateway) speaks the native chat
    protocol but requires an X-API-Key header."""

    def test_ollama_client_sends_custom_headers(self):
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["x-api-key"] = request.headers.get("X-API-Key")
            return _ollama_ok({"ok": True})

        ollama = OllamaClient(
            base_url="http://test:11434",
            model="m",
            transport=httpx.MockTransport(handler),
            headers={"X-API-Key": "secret"},
        )
        ollama.chat_json(kind="k", system="s", user="u")
        self.assertEqual(captured["x-api-key"], "secret")

    def test_gateway_builds_x_api_key_header_from_env(self):
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "lab-key"}):
            client = LLMGateway(provider="ollama")._build_ollama()
        self.assertEqual(client._headers.get("X-API-Key"), "lab-key")

    def test_gateway_omits_header_when_no_key(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_API_KEY", None)
            client = LLMGateway(provider="ollama")._build_ollama()
        self.assertEqual(client._headers, {})
