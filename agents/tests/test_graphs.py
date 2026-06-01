from __future__ import annotations

from typing import Any
from unittest.mock import patch

from django.test import SimpleTestCase
from langgraph.checkpoint.memory import MemorySaver

from agents.graphs.end_to_end import build_end_to_end_graph
from agents.graphs.feasibility import build_feasibility_graph
from agents.graphs.gap_detection import build_gap_detection_graph


def _recorder(name: str, order: list[str], ret: dict) -> Any:
    def fn(*args: Any, **kwargs: Any) -> dict:
        order.append(name)
        return ret

    return fn


def _patch_facades(order: list[str]):
    return (
        patch(
            "agents.tools_research.run_mapping",
            _recorder("mapping", order, {"status": "success"}),
        ),
        patch(
            "agents.tools_research.run_gap_detection",
            _recorder("gap_detection", order, {"status": "success"}),
        ),
        patch(
            "agents.tools_research.run_feasibility",
            _recorder("feasibility", order, {"assessed_count": 2}),
        ),
        patch(
            "agents.tools_research.run_prioritization",
            _recorder("prioritize", order, {"ranked": 2}),
        ),
        patch(
            "agents.tools_research.run_explanation",
            _recorder("explanation", order, {"confidence_summary": {"high": 2}}),
        ),
    )


_INPUT = {"mapping_job_id": 1, "gap_detection_job_id": 2, "stats": {}}


class OrchestrationGraphTests(SimpleTestCase):
    def test_end_to_end_runs_all_stages_in_order(self):
        order: list[str] = []
        p1, p2, p3, p4, p5 = _patch_facades(order)
        with p1, p2, p3, p4, p5:
            graph = build_end_to_end_graph()
            final = graph.invoke(dict(_INPUT))

        self.assertEqual(
            order,
            ["mapping", "gap_detection", "feasibility", "prioritize", "explanation"],
        )
        self.assertEqual(final["stats"]["mapping"]["status"], "success")
        self.assertEqual(final["stats"]["feasibility"]["assessed_count"], 2)
        self.assertEqual(final["stats"]["prioritize"]["ranked"], 2)
        self.assertEqual(
            final["stats"]["explanation"]["confidence_summary"], {"high": 2}
        )

    def test_gap_detection_graph_stops_after_gap_detection(self):
        order: list[str] = []
        p1, p2, p3, p4, p5 = _patch_facades(order)
        with p1, p2, p3, p4, p5:
            graph = build_gap_detection_graph()
            final = graph.invoke(dict(_INPUT))

        self.assertEqual(order, ["mapping", "gap_detection"])
        self.assertNotIn("feasibility", final["stats"])

    def test_feasibility_graph_assesses_then_prioritizes(self):
        order: list[str] = []
        p1, p2, p3, p4, p5 = _patch_facades(order)
        with p1, p2, p3, p4, p5:
            graph = build_feasibility_graph()
            final = graph.invoke(dict(_INPUT))

        self.assertEqual(order, ["feasibility", "prioritize"])
        self.assertEqual(final["stats"]["prioritize"]["ranked"], 2)

    def test_checkpointer_persists_final_state(self):
        order: list[str] = []
        p1, p2, p3, p4, p5 = _patch_facades(order)
        with p1, p2, p3, p4, p5:
            graph = build_end_to_end_graph(checkpointer=MemorySaver())
            config = {"configurable": {"thread_id": "run-1"}}
            graph.invoke(dict(_INPUT), config=config)
            snapshot = graph.get_state(config)

        self.assertEqual(snapshot.values["stats"]["prioritize"]["ranked"], 2)
