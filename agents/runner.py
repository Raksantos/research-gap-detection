from __future__ import annotations

from typing import Any

from django.utils import timezone
from langgraph.types import Command

from agents.graphs.checkpoint import get_checkpointer
from agents.graphs.end_to_end import build_end_to_end_graph
from agents.graphs.feasibility import build_feasibility_graph
from agents.graphs.gap_detection import build_gap_detection_graph
from agents.models import AgentHumanReview, AgentRun

GRAPH_BUILDERS = {
    AgentRun.Graph.END_TO_END: build_end_to_end_graph,
    AgentRun.Graph.GAP_DETECTION: build_gap_detection_graph,
    AgentRun.Graph.FEASIBILITY: build_feasibility_graph,
}


def run_metrics(run: AgentRun) -> dict[str, Any]:
    """Operational metrics for a run (paper, Section VIII.B): wall-clock runtime
    and the number of pipeline stages executed (a tool-call proxy at the
    orchestration level). LLM token cost is not tracked anywhere yet, so it is
    omitted rather than estimated."""
    runtime = None
    if run.finished_at and run.created_at:
        runtime = (run.finished_at - run.created_at).total_seconds()
    stats = run.stats or {}
    return {
        "runtime_seconds": runtime,
        "stages_completed": len(stats),
        "stages": sorted(stats.keys()),
    }


def start_run(run: AgentRun, *, checkpointer: Any | None = None) -> AgentRun:
    """Begin a run's graph. Transitions to running, then to either
    awaiting_human_review (paused at a HITL node) or success/failed."""
    run.status = AgentRun.Status.RUNNING
    run.error = ""
    run.save(update_fields=["status", "error", "updated_at"])
    graph = _build(run, checkpointer)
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
        "mapping_job_id": cfg.get("mapping_job_id"),
        "gap_detection_job_id": cfg.get("gap_detection_job_id"),
        "max_gaps": cfg.get("max_gaps"),
        "hitl": cfg.get("hitl", {"gap_approval": True}),
        "stats": {},
    }


def _drive(run: AgentRun, graph: Any, graph_input: Any) -> AgentRun:
    try:
        result = graph.invoke(graph_input, config=_config(run))
    except Exception as exc:
        run.status = AgentRun.Status.FAILED
        run.error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "error", "finished_at", "updated_at"])
        raise

    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value
        node = payload.get("node", "") if isinstance(payload, dict) else ""
        run.status = AgentRun.Status.AWAITING_HUMAN_REVIEW
        run.current_node = node
        run.save(update_fields=["status", "current_node", "updated_at"])
        AgentHumanReview.objects.create(run=run, node=node, payload_in=payload)
        return run

    run.status = AgentRun.Status.SUCCESS
    run.current_node = ""
    run.stats = result.get("stats", {})
    # Bridge to the gap job the graph produced so the UI can link to its gaps
    # and report. None for the feasibility-only graph, which takes the id in.
    run.related_job_id = result.get("gap_detection_job_id") or run.related_job_id
    run.finished_at = timezone.now()
    run.save(
        update_fields=[
            "status",
            "current_node",
            "stats",
            "related_job_id",
            "finished_at",
            "updated_at",
        ]
    )
    return run
