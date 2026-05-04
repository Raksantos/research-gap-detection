from __future__ import annotations

import json

import httpx
from django.test import TestCase

from gaps.models import LLMResponseCache
from gaps.services.llm_client import OllamaClient


def _ok_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={"message": {"content": json.dumps(payload)}},
    )


class _Recorder:
    """Counts requests and serves canned responses in order."""

    def __init__(self, responses: list[httpx.Response]):
        self._responses = list(responses)
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return self._responses.pop(0)


class ClassifyAbstractTests(TestCase):
    def test_cache_miss_then_hit(self):
        canned = {
            "has_implicit_gap": True,
            "gap_phrases": [
                {"phrase_type": "future_work", "quote": "we leave X for future work", "confidence": 0.9}
            ],
            "candidate_gap_topics": ["X"],
        }
        recorder = _Recorder([_ok_response(canned)])
        client = OllamaClient(
            base_url="http://ollama:11434",
            model="llama3.2:3b",
            transport=httpx.MockTransport(recorder),
        )

        first = client.classify_abstract("Title", "Abstract.")
        self.assertFalse(first.cached)
        self.assertTrue(first.has_implicit_gap)
        self.assertEqual(first.candidate_gap_topics, ["X"])
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(LLMResponseCache.objects.count(), 1)

        # Second call with same payload must hit the cache; transport not called.
        second = client.classify_abstract("Title", "Abstract.")
        self.assertTrue(second.cached)
        self.assertEqual(recorder.calls, 1)

    def test_cache_key_includes_model_and_prompt_version(self):
        canned = {"has_implicit_gap": False, "gap_phrases": [], "candidate_gap_topics": []}
        recorder_a = _Recorder([_ok_response(canned), _ok_response(canned)])
        ca = OllamaClient(model="m1", transport=httpx.MockTransport(recorder_a))
        ca.classify_abstract("T", "A")

        # Different model → different cache key → another HTTP call.
        recorder_b = _Recorder([_ok_response(canned)])
        cb = OllamaClient(model="m2", transport=httpx.MockTransport(recorder_b))
        cb.classify_abstract("T", "A")
        self.assertEqual(recorder_b.calls, 1)
        self.assertEqual(LLMResponseCache.objects.count(), 2)

    def test_retry_on_transient_500_then_success(self):
        canned = {"has_implicit_gap": False, "gap_phrases": [], "candidate_gap_topics": []}
        recorder = _Recorder(
            [
                httpx.Response(500, json={"error": "boom"}),
                httpx.Response(500, json={"error": "boom"}),
                _ok_response(canned),
            ]
        )
        client = OllamaClient(transport=httpx.MockTransport(recorder))
        result = client.classify_abstract("T", "A")
        self.assertEqual(recorder.calls, 3)
        self.assertFalse(result.has_implicit_gap)

    def test_retry_exhausts_then_propagates(self):
        recorder = _Recorder(
            [
                httpx.Response(500, json={}),
                httpx.Response(500, json={}),
                httpx.Response(500, json={}),
            ]
        )
        client = OllamaClient(transport=httpx.MockTransport(recorder))
        with self.assertRaises(httpx.HTTPStatusError):
            client.classify_abstract("T", "A")
        self.assertEqual(recorder.calls, 3)
        # Failed call must NOT be cached.
        self.assertEqual(LLMResponseCache.objects.count(), 0)

    def test_non_json_content_raises(self):
        recorder = _Recorder(
            [httpx.Response(200, json={"message": {"content": "not-a-json"}})] * 3
        )
        client = OllamaClient(transport=httpx.MockTransport(recorder))
        with self.assertRaises(ValueError):
            client.classify_abstract("T", "A")
        # All retries exhausted on JSON parse failure.
        self.assertEqual(recorder.calls, 3)


class SummarizeGapTests(TestCase):
    def test_summarize_caches_per_payload(self):
        canned = {"summary": "S", "rationale": "R"}
        recorder = _Recorder([_ok_response(canned)])
        client = OllamaClient(transport=httpx.MockTransport(recorder))

        first = client.summarize_gap("BERT", "NER", ["q1", "q2"])
        self.assertEqual(first.summary, "S")
        self.assertEqual(first.rationale, "R")
        self.assertFalse(first.cached)

        # Same inputs → cache hit.
        second = client.summarize_gap("BERT", "NER", ["q1", "q2"])
        self.assertTrue(second.cached)
        self.assertEqual(recorder.calls, 1)

    def test_summarize_distinct_quotes_miss_cache(self):
        canned = {"summary": "S", "rationale": "R"}
        recorder = _Recorder([_ok_response(canned), _ok_response(canned)])
        client = OllamaClient(transport=httpx.MockTransport(recorder))
        client.summarize_gap("BERT", "NER", ["q1"])
        client.summarize_gap("BERT", "NER", ["q2"])  # different quote → new key
        self.assertEqual(recorder.calls, 2)

    def test_classify_and_summarize_have_separate_keys(self):
        # Same string payload but different "kind" must not collide.
        canned_classify = {
            "has_implicit_gap": False,
            "gap_phrases": [],
            "candidate_gap_topics": [],
        }
        canned_summary = {"summary": "S", "rationale": "R"}
        recorder = _Recorder(
            [_ok_response(canned_classify), _ok_response(canned_summary)]
        )
        client = OllamaClient(transport=httpx.MockTransport(recorder))
        client.classify_abstract("X", "Y")
        client.summarize_gap("X", "Y", [])  # could hash to same string without "kind"
        self.assertEqual(recorder.calls, 2)
        self.assertEqual(LLMResponseCache.objects.count(), 2)
