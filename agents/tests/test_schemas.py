from __future__ import annotations

from django.test import SimpleTestCase

from agents.schemas import GapDraftModel, QueryPlanModel, ReviewModel


class SchemaTests(SimpleTestCase):
    """Covers the agent JSON-contract schemas."""

    def test_review_action_is_coerced(self):
        """An invalid action becomes ``rewrite``; a valid one is lower-cased."""
        self.assertEqual(ReviewModel(action="maybe").action, "rewrite")
        self.assertEqual(ReviewModel(action="APPROVE").action, "approve")

    def test_defaults_and_extra_keys_ignored(self):
        """Missing fields default and unknown keys are dropped."""
        model = GapDraftModel.model_validate({"summary": "s", "junk": 1})
        self.assertEqual(model.summary, "s")
        self.assertEqual(model.rationale, "")
        self.assertEqual(model.reasoning_steps, [])

    def test_query_plan_optional_years_default_none(self):
        """Optional year bounds default to ``None``."""
        model = QueryPlanModel.model_validate({"query": "q"})
        self.assertIsNone(model.year_min)
        self.assertIsNone(model.year_max)
