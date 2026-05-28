from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.graphs.nodes import gap_detection_node, mapping_node
from agents.graphs.state import OrchestrationState


def build_gap_detection_graph(checkpointer: Any | None = None):
    """mapping -> gap_detection. Produces gaps (with evidence) from a corpus."""
    graph = StateGraph(OrchestrationState)
    graph.add_node("mapping", mapping_node)
    graph.add_node("gap_detection", gap_detection_node)
    graph.add_edge(START, "mapping")
    graph.add_edge("mapping", "gap_detection")
    graph.add_edge("gap_detection", END)
    return graph.compile(checkpointer=checkpointer)
