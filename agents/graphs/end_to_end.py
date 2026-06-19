from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.graphs.nodes import (
    explanation_node,
    feasibility_node,
    gap_approval_node,
    gap_detection_node,
    ingestion_node,
    mapping_node,
    prioritize_node,
    query_generation_node,
)
from agents.graphs.state import OrchestrationState


def build_end_to_end_graph(checkpointer: Any | None = None):
    """[query_generation] -> [ingestion] -> mapping -> gap_detection ->
    [HITL gap_approval] -> feasibility -> prioritize -> explanation.

    The query_generation node derives a search query from a `theme` when no
    explicit `query` is given (theme-only autonomy); it is a no-op otherwise.
    The ingestion node is a no-op unless a `query` (generated or supplied) is
    present, in which case the run ingests first and scopes the map to those
    documents. The gap_approval node pauses for human review when
    `hitl.gap_approval` is set; pausing requires a checkpointer. The terminal
    explanation node assembles the auditable report.
    """
    graph = StateGraph(OrchestrationState)
    graph.add_node("query_generation", query_generation_node)
    graph.add_node("ingestion", ingestion_node)
    graph.add_node("mapping", mapping_node)
    graph.add_node("gap_detection", gap_detection_node)
    graph.add_node("gap_approval", gap_approval_node)
    graph.add_node("feasibility", feasibility_node)
    graph.add_node("prioritize", prioritize_node)
    graph.add_node("explanation", explanation_node)
    graph.add_edge(START, "query_generation")
    graph.add_edge("query_generation", "ingestion")
    graph.add_edge("ingestion", "mapping")
    graph.add_edge("mapping", "gap_detection")
    graph.add_edge("gap_detection", "gap_approval")
    graph.add_edge("gap_approval", "feasibility")
    graph.add_edge("feasibility", "prioritize")
    graph.add_edge("prioritize", "explanation")
    graph.add_edge("explanation", END)
    return graph.compile(checkpointer=checkpointer)
