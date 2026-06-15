from __future__ import annotations

from agents.graphs.state import OrchestrationState

# The orchestration graph defines the macro flow (the hybrid decision); each
# node runs a deterministic stage via the pipeline facades in
# `agents.tools_research`. Dynamic tool-use lives inside individual agents
# (e.g. the Researcher), not at this level.


def mapping_node(state: OrchestrationState) -> dict:
    from agents.tools_research import run_mapping
    from mapping.models import MappingJob

    job_id = state.get("mapping_job_id")
    if job_id is None:
        # Self-create over the whole project corpus (empty filter = all docs)
        # so the graph runs end-to-end without a pre-made mapping job.
        job = MappingJob.objects.create(
            project_id=state["project_id"],
            status=MappingJob.Status.PENDING,
            document_filter={},
        )
        job_id = job.id

    stats = run_mapping(job_id)
    return {"mapping_job_id": job_id, "stats": {"mapping": stats}}


def gap_detection_node(state: OrchestrationState) -> dict:
    from agents.tools_research import run_gap_detection
    from gaps.models import GapDetectionJob
    from mapping.models import MappingJob

    job_id = state.get("gap_detection_job_id")
    if job_id is None:
        mapping_job = MappingJob.objects.get(pk=state["mapping_job_id"])
        job = GapDetectionJob.objects.create(
            project=mapping_job.project,
            mapping_job=mapping_job,
            status=GapDetectionJob.Status.PENDING,
        )
        job_id = job.id

    summary = run_gap_detection(job_id, max_gaps=state.get("max_gaps"))
    return {"gap_detection_job_id": job_id, "stats": {"gap_detection": summary}}


def gap_approval_node(state: OrchestrationState) -> dict:
    """HITL pause: surface the detected gaps and wait for human approval before
    feasibility. No-op when `hitl.gap_approval` is off."""
    from langgraph.types import interrupt

    if not state.get("hitl", {}).get("gap_approval"):
        return {}

    from gaps.models import Gap

    gaps = list(
        Gap.objects.filter(job_id=state["gap_detection_job_id"]).values(
            "id", "summary", "rarity_score"
        )
    )
    decision = interrupt({"node": "gap_approval", "gaps": gaps})
    approved = decision.get("approved_gap_ids") if isinstance(decision, dict) else None
    return {"approved_gap_ids": approved}


def feasibility_node(state: OrchestrationState) -> dict:
    from agents.tools_research import run_feasibility

    summary = run_feasibility(
        state["gap_detection_job_id"], max_gaps=state.get("max_gaps")
    )
    return {"stats": {"feasibility": summary}}


def prioritize_node(state: OrchestrationState) -> dict:
    from agents.tools_research import run_prioritization

    return {"stats": {"prioritize": run_prioritization(state["gap_detection_job_id"])}}


def explanation_node(state: OrchestrationState) -> dict:
    """Final stage (paper, Fig. 1 "Explanation"): build the auditable,
    evidence-grounded report and record its digest in the run stats."""
    from agents.tools_research import run_explanation

    return {"stats": {"explanation": run_explanation(state["gap_detection_job_id"])}}
