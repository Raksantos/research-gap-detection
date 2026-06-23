from __future__ import annotations

from django.test import TestCase

from agents.llm import LLMGateway


class _UsageRecorder:
    """A litellm.completion stand-in that reports token usage."""

    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        return {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }


class TokenAccountingTests(TestCase):
    def test_accumulates_usage_on_real_calls(self):
        gw = LLMGateway(
            model="test-model", prompt_version="t", completion_fn=_UsageRecorder()
        )
        gw.chat_json(kind="k", system="s", user="u1")
        gw.chat_json(kind="k", system="s", user="u2")
        self.assertEqual(gw.usage["calls"], 2)
        self.assertEqual(gw.usage["prompt_tokens"], 20)
        self.assertEqual(gw.usage["total_tokens"], 30)

    def test_cached_call_is_not_counted_again(self):
        recorder = _UsageRecorder()
        gw = LLMGateway(model="test-model", prompt_version="t", completion_fn=recorder)
        gw.chat_json(kind="k", system="s", user="same")
        gw.chat_json(kind="k", system="s", user="same")
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(gw.usage["calls"], 1)
