from __future__ import annotations

import os
from unittest.mock import patch

from django.test import TestCase

from agents.reviewer import REVIEWER_PROMPT_VERSION, ReviewerAgent
from agents.tests._helpers import make_gateway


class ReviewerAgentTests(TestCase):
    def test_reviews_gap_draft_and_caches(self):
        gw, rec = make_gateway(
            [
                {
                    "action": "approve",
                    "critique": "Grounded.",
                    "suggested_edits": {},
                }
            ]
        )
        reviewer = ReviewerAgent(gateway=gw)

        first = reviewer.review_gap_draft(
            summary="S",
            rationale="R",
            entity_a="BERT",
            entity_b="NER",
            evidence_quotes=["future work on BERT for NER"],
        )
        self.assertEqual(first.action, "approve")
        self.assertFalse(first.cached)
        self.assertEqual(len(rec.calls), 1)

        again = reviewer.review_gap_draft(
            summary="S",
            rationale="R",
            entity_a="BERT",
            entity_b="NER",
            evidence_quotes=["future work on BERT for NER"],
        )
        self.assertTrue(again.cached)
        self.assertEqual(len(rec.calls), 1)

    def test_invalid_action_defaults_to_rewrite(self):
        gw, _ = make_gateway([{"action": "maybe", "critique": "Too vague."}])
        result = ReviewerAgent(gateway=gw).review_gap_draft(
            summary="S",
            rationale="R",
            entity_a="A",
            entity_b="B",
            evidence_quotes=["e"],
        )
        self.assertEqual(result.action, "rewrite")

    def test_feasibility_context_reaches_prompt(self):
        gw, rec = make_gateway([{"action": "approve", "critique": "ok"}])
        ReviewerAgent(gateway=gw).review_feasibility_draft(
            justification="Feasible",
            scores={"overall": 0.8},
            matched_datasets=[{"name": "dataset-token"}],
            matched_benchmarks=[],
            matched_frameworks=[],
        )
        user_msg = rec.calls[0]["messages"][1]["content"]
        self.assertIn("dataset-token", user_msg)
        self.assertIn("overall", user_msg)


class ReviewerConstructionTests(TestCase):
    def test_default_gateway_uses_reviewer_prompt_version(self):
        with patch.dict(os.environ, {"LLM_MODEL": "test-model"}):
            self.assertEqual(
                ReviewerAgent().gateway.prompt_version, REVIEWER_PROMPT_VERSION
            )
