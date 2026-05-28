from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.graphs.nodes import (
    feasibility_node,
    gap_approval_node,
    gap_detection_node,
    mapping_node,
    prioritize_node,
)
from agents.graphs.state import OrchestrationState


def build_end_to_end_graph(checkpointer: Any | None = None):
    """mapping -> gap_detection -> [HITL gap_approval] -> feasibility -> prioritize.

    The gap_approval node pauses for human review when `hitl.gap_approval` is
    set in the run state; otherwise it passes through. Pausing requires a
    checkpointer.
    """
    graph = StateGraph(OrchestrationState)
    graph.add_node("mapping", mapping_node)
    graph.add_node("gap_detection", gap_detection_node)
    graph.add_node("gap_approval", gap_approval_node)
    graph.add_node("feasibility", feasibility_node)
    graph.add_node("prioritize", prioritize_node)
    graph.add_edge(START, "mapping")
    graph.add_edge("mapping", "gap_detection")
    graph.add_edge("gap_detection", "gap_approval")
    graph.add_edge("gap_approval", "feasibility")
    graph.add_edge("feasibility", "prioritize")
    graph.add_edge("prioritize", END)
    return graph.compile(checkpointer=checkpointer)
