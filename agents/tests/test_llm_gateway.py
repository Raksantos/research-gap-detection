from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import patch

from django.test import TestCase

from agents.llm import LLMGateway, build_gateway
from gaps.models import LLMResponseCache


class _Recorder:
    """Drop-in for ``litellm.completion`` capturing calls and serving JSON."""

    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self._contents.pop(0)}}]}


class LLMGatewayCacheTests(TestCase):
    def test_calls_model_and_caches(self):
        rec = _Recorder([json.dumps({"hello": "world"})])
        gw = LLMGateway(model="gpt-4o", completion_fn=rec)

        first, cached_a = gw.chat_json(kind="k", system="sys", user="usr")
        self.assertEqual(first, {"hello": "world"})
        self.assertFalse(cached_a)
        self.assertEqual(len(rec.calls), 1)
        sent = rec.calls[0]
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
        self.assertEqual(len(rec.calls), 1)

    def test_force_refresh_bypasses_cache_but_saves(self):
        rec = _Recorder([json.dumps({"v": 1}), json.dumps({"v": 2})])
        gw = LLMGateway(model="gpt-4o", completion_fn=rec)

        gw.chat_json(kind="k", system="s", user="u")
        refreshed, cached = gw.chat_json(
            kind="k", system="s", user="u", force_refresh=True
        )
        self.assertEqual(refreshed, {"v": 2})
        self.assertFalse(cached)
        self.assertEqual(len(rec.calls), 2)
        self.assertEqual(LLMResponseCache.objects.count(), 1)
        self.assertEqual(LLMResponseCache.objects.get().response, {"v": 2})

    def test_cache_segregated_by_model(self):
        LLMGateway(
            model="m1", completion_fn=_Recorder([json.dumps({"from": "a"})])
        ).chat_json(kind="k", system="s", user="u")
        LLMGateway(
            model="m2", completion_fn=_Recorder([json.dumps({"from": "b"})])
        ).chat_json(kind="k", system="s", user="u")
        self.assertEqual(LLMResponseCache.objects.count(), 2)

    def test_distinct_kinds_have_separate_keys(self):
        rec = _Recorder([json.dumps({"x": 1}), json.dumps({"x": 1})])
        gw = LLMGateway(model="m", completion_fn=rec)
        gw.chat_json(kind="a", system="s", user="u")
        gw.chat_json(kind="b", system="s", user="u")
        self.assertEqual(len(rec.calls), 2)
        self.assertEqual(LLMResponseCache.objects.count(), 2)


class LLMGatewayBehaviorTests(TestCase):
    def test_non_json_content_raises_value_error(self):
        gw = LLMGateway(model="gpt-4o", completion_fn=_Recorder(["not json"]))
        with self.assertRaises(ValueError):
            gw.chat_json(kind="k", system="s", user="u")

    def test_retries_transient_failures_then_succeeds(self):
        attempts: list[int] = []

        def flaky(**kwargs: Any) -> dict[str, Any]:
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("transient boom")
            return {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}

        gw = LLMGateway(model="gpt-4o", completion_fn=flaky)
        with patch("time.sleep"):
            result, cached = gw.chat_json(kind="k", system="s", user="u")
        self.assertEqual(result, {"ok": True})
        self.assertFalse(cached)
        self.assertEqual(len(attempts), 3)

    def test_max_tokens_is_forwarded(self):
        rec = _Recorder([json.dumps({"ok": True})])
        gw = LLMGateway(model="gpt-4o", completion_fn=rec)
        gw.chat_json(kind="k", system="s", user="u", max_tokens=128)
        self.assertEqual(rec.calls[0]["max_tokens"], 128)


class LLMGatewayConfigTests(TestCase):
    def test_model_read_from_env(self):
        with patch.dict(os.environ, {"LLM_MODEL": "gpt-4o-mini"}):
            self.assertEqual(LLMGateway().model, "gpt-4o-mini")
            self.assertEqual(build_gateway().model, "gpt-4o-mini")

    def test_missing_model_raises(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_MODEL", None)
            with self.assertRaises(ValueError):
                LLMGateway()

    def test_api_base_is_forwarded_when_set(self):
        rec = _Recorder([json.dumps({"ok": True})])
        with patch.dict(os.environ, {"LLM_API_BASE": "http://host:8000/v1"}):
            gw = LLMGateway(model="openai/local-model", completion_fn=rec)
            self.assertEqual(gw.base_url, "http://host:8000/v1")
            gw.chat_json(kind="k", system="s", user="u")
        self.assertEqual(rec.calls[0]["api_base"], "http://host:8000/v1")

    def test_no_api_base_when_unset(self):
        rec = _Recorder([json.dumps({"ok": True})])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_API_BASE", None)
            gw = LLMGateway(model="gpt-4o", completion_fn=rec)
            self.assertEqual(gw.base_url, "")
            gw.chat_json(kind="k", system="s", user="u")
        self.assertNotIn("api_base", rec.calls[0])
