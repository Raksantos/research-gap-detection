from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.graphs.nodes import feasibility_node, prioritize_node
from agents.graphs.state import OrchestrationState


def build_feasibility_graph(checkpointer: Any | None = None):
    """feasibility -> prioritize. Assesses and ranks the gaps of a job."""
    graph = StateGraph(OrchestrationState)
    graph.add_node("feasibility", feasibility_node)
    graph.add_node("prioritize", prioritize_node)
    graph.add_edge(START, "feasibility")
    graph.add_edge("feasibility", "prioritize")
    graph.add_edge("prioritize", END)
    return graph.compile(checkpointer=checkpointer)
