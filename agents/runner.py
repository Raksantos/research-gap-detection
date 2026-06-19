from __future__ import annotations

import logging
from typing import Any

from django.utils import timezone
from langgraph.types import Command

from agents.graphs.checkpoint import get_checkpointer
from agents.graphs.end_to_end import build_end_to_end_graph
from agents.graphs.feasibility import build_feasibility_graph
from agents.graphs.gap_detection import build_gap_detection_graph
from agents.models import AgentHumanReview, AgentRun
from core.locks import project_lock

log = logging.getLogger(__name__)

GRAPH_BUILDERS = {
    AgentRun.Graph.END_TO_END: build_end_to_end_graph,
    AgentRun.Graph.GAP_DETECTION: build_gap_detection_graph,
    AgentRun.Graph.FEASIBILITY: build_feasibility_graph,
}


def _agents_digest(stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize which of the four agents participated in a run.

    Args:
        stats: The run's merged per-stage stats.

    Returns:
        One entry per agent (Researcher, Writer, Reviewer, Prioritizer) with a
        ``ran`` flag and a short ``detail`` string derived from the stage stats.
    """
    gap_stats = (stats.get("gap_detection") or {}).get("stats") or {}
    agent_stats = gap_stats.get("agents") or {}
    feasibility = stats.get("feasibility") or {}
    prioritize = stats.get("prioritize") or {}
    writer_calls = agent_stats.get("writer_calls", 0)
    reviewer_calls = agent_stats.get("reviewer_calls", 0)
    return [
        {
            "name": "Researcher",
            "ran": "feasibility" in stats,
            "detail": f"{feasibility.get('assessed_count', 0)} gap(s) assessed",
        },
        {
            "name": "Writer",
            "ran": writer_calls > 0,
            "detail": f"{writer_calls} gap draft(s)",
        },
        {
            "name": "Reviewer",
            "ran": reviewer_calls > 0,
            "detail": f"{agent_stats.get('reviewer_rewrites', 0)} rewrite(s) of "
            f"{reviewer_calls} review(s)",
        },
        {
            "name": "Prioritizer",
            "ran": "prioritize" in stats,
            "detail": f"{prioritize.get('ranked', 0)} gap(s) ranked",
        },
    ]


def run_metrics(run: AgentRun) -> dict[str, Any]:
    """Operational metrics for a run.

    Args:
        run: The agent run to summarize.

    Returns:
        Wall-clock runtime, the number of pipeline stages executed (a tool-call
        proxy at the orchestration level), the stage names, and a per-agent
        participation digest. LLM token cost is not tracked, so it is omitted.
    """
    runtime = None
    if run.finished_at and run.created_at:
        runtime = (run.finished_at - run.created_at).total_seconds()
    stats = run.stats or {}
    return {
        "runtime_seconds": runtime,
        "stages_completed": len(stats),
        "stages": sorted(stats.keys()),
        "agents": _agents_digest(stats),
    }


def start_run(run: AgentRun, *, checkpointer: Any | None = None) -> AgentRun:
    """Begin a run's graph. Transitions to running, then to either
    awaiting_human_review (paused at a HITL node) or success/failed."""
    run.status = AgentRun.Status.RUNNING
    run.error = ""
    run.save(update_fields=["status", "error", "updated_at"])
    graph = _build(run, checkpointer)
    with project_lock(run.project_id) as acquired:
        if not acquired:
            log.warning(
                "project %s busy; agent run %s proceeding best-effort",
                run.project_id,
                run.id,
            )
        return _drive(run, graph, _initial_state(run))


def resume_run(
    run: AgentRun,
    decision: dict,
    *,
    decided_by_id: int | None = None,
    checkpointer: Any | None = None,
) -> AgentRun:
    """Resume a paused run with a human decision, recording it on the pending
    review and continuing the graph from its checkpoint."""
    review = run.reviews.filter(decided_at__isnull=True).order_by("-created_at").first()
    if review is not None:
        review.payload_out = decision
        review.decided_at = timezone.now()
        review.decided_by_id = decided_by_id
        review.save(update_fields=["payload_out", "decided_at", "decided_by"])

    run.status = AgentRun.Status.RUNNING
    run.save(update_fields=["status", "updated_at"])
    graph = _build(run, checkpointer)
    with project_lock(run.project_id):
        return _drive(run, graph, Command(resume=decision))


def _build(run: AgentRun, checkpointer: Any | None):
    builder = GRAPH_BUILDERS[run.graph]
    return builder(checkpointer=checkpointer or get_checkpointer())


def _config(run: AgentRun) -> dict:
    return {"configurable": {"thread_id": str(run.id)}}


def _initial_state(run: AgentRun) -> dict:
    cfg = run.config or {}
    return {
        "project_id": run.project_id,
        "theme": cfg.get("theme"),
        "query": cfg.get("query"),
        "sources": cfg.get("sources"),
        "limit": cfg.get("limit"),
        "mapping_job_id": cfg.get("mapping_job_id"),
        "gap_detection_job_id": cfg.get("gap_detection_job_id"),
        "max_gaps": cfg.get("max_gaps"),
        "hitl": cfg.get("hitl", {"gap_approval": True}),
        "stats": {},
    }


def _persist_node_progress(run: AgentRun, node_name: str, update: dict) -> None:
    """Persist incremental progress after a graph node so the UI can follow the
    run live: current stage, created sub-job ids, and per-stage stats as they
    land (instead of only at the end of a ~minutes-long run)."""
    fields = ["current_node", "updated_at"]
    run.current_node = node_name
    update = update or {}
    if update.get("mapping_job_id") is not None:
        run.mapping_job_id = update["mapping_job_id"]
        fields.append("mapping_job_id")
    if update.get("gap_detection_job_id") is not None:
        run.gap_detection_job_id = update["gap_detection_job_id"]
        fields.append("gap_detection_job_id")
    if update.get("stats"):
        run.stats = {**(run.stats or {}), **update["stats"]}
        fields.append("stats")
    run.save(update_fields=fields)


def _drive(run: AgentRun, graph: Any, graph_input: Any) -> AgentRun:
    interrupt_value = None
    try:
        for chunk in graph.stream(
            graph_input, config=_config(run), stream_mode="updates"
        ):
            if "__interrupt__" in chunk:
                interrupt_value = chunk["__interrupt__"]
                continue
            for node_name, update in chunk.items():
                _persist_node_progress(run, node_name, update)
    except Exception as exc:
        run.status = AgentRun.Status.FAILED
        run.error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "error", "finished_at", "updated_at"])
        raise

    if interrupt_value:
        payload = interrupt_value[0].value
        node = payload.get("node", "") if isinstance(payload, dict) else ""
        run.status = AgentRun.Status.AWAITING_HUMAN_REVIEW
        run.current_node = node
        run.save(update_fields=["status", "current_node", "updated_at"])
        AgentHumanReview.objects.create(run=run, node=node, payload_in=payload)
        return run

    final = graph.get_state(_config(run)).values
    run.status = AgentRun.Status.SUCCESS
    run.current_node = ""
    run.stats = final.get("stats", {})
    run.related_job_id = final.get("gap_detection_job_id") or run.related_job_id
    run.mapping_job_id = final.get("mapping_job_id") or run.mapping_job_id
    run.gap_detection_job_id = (
        final.get("gap_detection_job_id") or run.gap_detection_job_id
    )
    run.finished_at = timezone.now()
    run.save(
        update_fields=[
            "status",
            "current_node",
            "stats",
            "related_job_id",
            "mapping_job_id",
            "gap_detection_job_id",
            "finished_at",
            "updated_at",
        ]
    )
    return run
