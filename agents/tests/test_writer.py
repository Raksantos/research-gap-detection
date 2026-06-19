from __future__ import annotations

import os
from unittest.mock import patch

from django.test import TestCase

from agents.tests._helpers import make_gateway
from agents.writer import WRITER_PROMPT_VERSION, WriterAgent
from gaps.models import LLMResponseCache


class WriterGapSummaryTests(TestCase):
    def test_parses_summary_and_rationale_then_caches(self):
        gw, rec = make_gateway([{"summary": "S", "rationale": "R"}])
        writer = WriterAgent(gateway=gw)

        draft = writer.draft_gap_summary(
            entity_a="BERT",
            entity_b="graph neural networks",
            evidence_quotes=["future work: combine the two"],
        )
        self.assertEqual(draft.summary, "S")
        self.assertEqual(draft.rationale, "R")
        self.assertFalse(draft.cached)
        self.assertEqual(len(rec.calls), 1)

        again = writer.draft_gap_summary(
            entity_a="BERT",
            entity_b="graph neural networks",
            evidence_quotes=["future work: combine the two"],
        )
        self.assertTrue(again.cached)
        self.assertEqual(len(rec.calls), 1)

    def test_entities_and_evidence_reach_the_prompt(self):
        gw, rec = make_gateway([{"summary": "S", "rationale": "R"}])
        WriterAgent(gateway=gw).draft_gap_summary(
            entity_a="entity-alpha",
            entity_b="entity-beta",
            evidence_quotes=["unique-evidence-token"],
        )
        user_msg = rec.calls[0]["messages"][1]["content"]
        self.assertIn("entity-alpha", user_msg)
        self.assertIn("entity-beta", user_msg)
        self.assertIn("unique-evidence-token", user_msg)

    def test_force_refresh_bypasses_cache(self):
        gw, rec = make_gateway(
            [
                {"summary": "S1", "rationale": "R1"},
                {"summary": "S2", "rationale": "R2"},
            ]
        )
        writer = WriterAgent(gateway=gw)

        writer.draft_gap_summary(entity_a="A", entity_b="B", evidence_quotes=["e"])
        refreshed = writer.draft_gap_summary(
            entity_a="A", entity_b="B", evidence_quotes=["e"], force_refresh=True
        )
        self.assertEqual(refreshed.summary, "S2")
        self.assertFalse(refreshed.cached)
        self.assertEqual(len(rec.calls), 2)


class WriterMemoryRecallTests(TestCase):
    def test_recall_injects_examples_into_prompt(self):
        gw, rec = make_gateway([{"summary": "S", "rationale": "R"}])
        writer = WriterAgent(
            gateway=gw,
            memory_recall=lambda query: ["prior-summary-example"],
        )
        writer.draft_gap_summary(entity_a="A", entity_b="B", evidence_quotes=["e"])
        user_msg = rec.calls[0]["messages"][1]["content"]
        self.assertIn("prior-summary-example", user_msg)

    def test_recall_respects_top_k(self):
        gw, rec = make_gateway([{"summary": "S", "rationale": "R"}])
        writer = WriterAgent(
            gateway=gw,
            memory_recall=lambda query: ["m1", "m2", "m3", "m4", "m5"],
            memory_top_k=2,
        )
        writer.draft_gap_summary(entity_a="A", entity_b="B", evidence_quotes=["e"])
        user_msg = rec.calls[0]["messages"][1]["content"]
        self.assertIn("m1", user_msg)
        self.assertIn("m2", user_msg)
        self.assertNotIn("m3", user_msg)

    def test_no_recall_leaves_prompt_clean(self):
        gw, rec = make_gateway([{"summary": "S", "rationale": "R"}])
        WriterAgent(gateway=gw).draft_gap_summary(
            entity_a="A", entity_b="B", evidence_quotes=["e"]
        )
        user_msg = rec.calls[0]["messages"][1]["content"]
        self.assertNotIn("style reference", user_msg)


class WriterFeasibilityJustificationTests(TestCase):
    def test_returns_justification(self):
        gw, rec = make_gateway([{"justification": "Feasible because datasets exist."}])
        draft = WriterAgent(gateway=gw).draft_feasibility_justification(
            gap_summary="a gap",
            gap_rationale="why it matters",
            terms=["t1", "t2"],
            scores={"overall": 0.7},
            cost_tier="low",
            complexity_tier="med",
            matched_datasets=[{"name": "ds"}],
            matched_benchmarks=[],
            matched_frameworks=[{"name": "fw"}],
        )
        self.assertEqual(draft.justification, "Feasible because datasets exist.")
        self.assertFalse(draft.cached)
        self.assertEqual(len(rec.calls), 1)


class WriterCacheSegregationTests(TestCase):
    def test_gap_and_feasibility_do_not_share_cache(self):
        gw, rec = make_gateway(
            [
                {"summary": "S", "rationale": "R"},
                {"justification": "J"},
            ]
        )
        writer = WriterAgent(gateway=gw)

        writer.draft_gap_summary(entity_a="A", entity_b="B", evidence_quotes=["e"])
        writer.draft_feasibility_justification(
            gap_summary="A",
            gap_rationale="B",
            terms=["e"],
            scores={},
            cost_tier="low",
            complexity_tier="low",
            matched_datasets=[],
            matched_benchmarks=[],
            matched_frameworks=[],
        )
        self.assertEqual(LLMResponseCache.objects.count(), 2)
        self.assertEqual(len(rec.calls), 2)


class WriterConstructionTests(TestCase):
    def test_default_gateway_uses_writer_prompt_version(self):
        with patch.dict(os.environ, {"LLM_MODEL": "test-model"}):
            self.assertEqual(
                WriterAgent().gateway.prompt_version, WRITER_PROMPT_VERSION
            )
