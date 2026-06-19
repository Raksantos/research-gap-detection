from __future__ import annotations

import os
from unittest.mock import patch

from django.test import TestCase

from agents.query_planner import QueryPlan, QueryPlannerAgent
from agents.tests._helpers import make_gateway


class QueryPlannerAgentTests(TestCase):
    """Covers theme -> search-plan generation and source filtering."""

    def test_plans_query_and_filters_unknown_sources(self):
        """A planned query is returned and unknown sources are dropped."""
        gw, _ = make_gateway(
            [
                {
                    "reasoning_steps": ["extract core concepts"],
                    "query": "graph neural networks drug discovery",
                    "sources": ["arxiv", "bogus", "openalex"],
                    "year_min": 2020,
                }
            ]
        )
        plan = QueryPlannerAgent(gateway=gw).plan("GNNs for drug discovery")
        self.assertEqual(plan.query, "graph neural networks drug discovery")
        self.assertEqual(plan.sources, ["arxiv", "openalex"])
        self.assertEqual(plan.year_min, 2020)
        self.assertEqual(plan.reasoning, ["extract core concepts"])

    def test_falls_back_to_theme_when_query_empty(self):
        """An empty model query falls back to the sanitized theme."""
        gw, _ = make_gateway([{"query": "", "sources": []}])
        plan = QueryPlannerAgent(gateway=gw).plan("Reinforcement learning for robotics")
        self.assertEqual(plan.query, "Reinforcement learning for robotics")


class QueryGenerationNodeTests(TestCase):
    """Covers the orchestration node wrapping the query planner."""

    def test_noop_without_theme_or_with_explicit_query(self):
        """The node is a no-op when no theme is set or a query already exists."""
        from agents.graphs.nodes import query_generation_node

        self.assertEqual(query_generation_node({"project_id": 1}), {})
        self.assertEqual(query_generation_node({"project_id": 1, "query": "set"}), {})

    def test_uses_planner_output(self):
        """A theme drives the planner and the result lands in state + stats."""
        from agents.graphs.nodes import query_generation_node

        plan = QueryPlan(
            query="q",
            sources=["arxiv"],
            year_min=None,
            year_max=None,
            reasoning=["r"],
            raw={},
            cached=False,
        )
        with (
            patch.dict(os.environ, {"LLM_MODEL": "test-model"}),
            patch("agents.query_planner.QueryPlannerAgent.plan", return_value=plan),
        ):
            out = query_generation_node({"project_id": 1, "theme": "robots"})
        self.assertEqual(out["query"], "q")
        self.assertEqual(out["sources"], ["arxiv"])
        self.assertEqual(out["stats"]["query_generation"]["theme"], "robots")

    def test_falls_back_when_planner_fails(self):
        """A planner failure falls back to the theme verbatim with defaults."""
        from agents.graphs.nodes import query_generation_node

        with patch(
            "agents.query_planner.QueryPlannerAgent.plan",
            side_effect=RuntimeError("boom"),
        ):
            out = query_generation_node({"project_id": 1, "theme": "robots"})
        self.assertEqual(out["query"], "robots")
        self.assertTrue(out["sources"])
