from __future__ import annotations

from typing import Any

from django.test import SimpleTestCase

from gaps.services.llm_client import (
    ClassificationResult,
    GapSummary,
    classify_abstract,
    summarize_gap,
)


class _FakeGateway:
    """Minimal LLMGateway stand-in: records calls and returns a canned payload."""

    def __init__(self, payload: dict[str, Any], *, cached: bool = False) -> None:
        self._payload = payload
        self._cached = cached
        self.calls: list[dict[str, Any]] = []

    def chat_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        schema: Any = None,
        max_tokens: int | None = None,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        self.calls.append({"kind": kind, "user": user, "force_refresh": force_refresh})
        return dict(self._payload), self._cached


class ClassifyAbstractTests(SimpleTestCase):
    def test_parses_classification(self):
        gw = _FakeGateway(
            {
                "has_implicit_gap": True,
                "gap_phrases": [
                    {"phrase_type": "future_work", "quote": "q", "confidence": 0.9}
                ],
                "candidate_gap_topics": ["X"],
            }
        )
        result = classify_abstract(gw, "Title", "Abstract.")
        self.assertIsInstance(result, ClassificationResult)
        self.assertTrue(result.has_implicit_gap)
        self.assertEqual(result.candidate_gap_topics, ["X"])
        self.assertEqual(gw.calls[0]["kind"], "classify")
        self.assertIn("Abstract.", gw.calls[0]["user"])

    def test_missing_fields_default_safely(self):
        result = classify_abstract(_FakeGateway({}), "T", "A")
        self.assertFalse(result.has_implicit_gap)
        self.assertEqual(result.gap_phrases, [])
        self.assertEqual(result.candidate_gap_topics, [])

    def test_propagates_cached_flag(self):
        result = classify_abstract(_FakeGateway({}, cached=True), "T", "A")
        self.assertTrue(result.cached)

    def test_force_refresh_is_forwarded(self):
        gw = _FakeGateway({})
        classify_abstract(gw, "T", "A", force_refresh=True)
        self.assertTrue(gw.calls[0]["force_refresh"])


class SummarizeGapTests(SimpleTestCase):
    def test_parses_summary(self):
        gw = _FakeGateway({"summary": "S", "rationale": "R"})
        result = summarize_gap(gw, "BERT", "NER", ["q1", "q2"])
        self.assertIsInstance(result, GapSummary)
        self.assertEqual(result.summary, "S")
        self.assertEqual(result.rationale, "R")
        self.assertEqual(gw.calls[0]["kind"], "summarize")

    def test_missing_fields_default_to_empty(self):
        result = summarize_gap(_FakeGateway({}), "A", "B", [])
        self.assertEqual(result.summary, "")
        self.assertEqual(result.rationale, "")
