from __future__ import annotations

from agents.graphs.state import OrchestrationState


def _bind_run_job(config, **job_ids) -> None:
    """Publish a just-created sub-job id onto the AgentRun so the UI can poll
    that stage's live progress before the (long) stage finishes.

    No-op outside a real run (graph-only tests pass no/synthetic thread_id).
    LangGraph injects `config` into nodes whose signature accepts it.
    """
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
    if not thread_id:
        return

    from django.core.exceptions import ValidationError

    from agents.models import AgentRun

    try:
        AgentRun.objects.filter(pk=thread_id).update(**job_ids)
    except ValueError, ValidationError:
        pass


def query_generation_node(state: OrchestrationState) -> dict:
    """First stage of theme-only autonomy: derive a search query from a theme.

    No-op when an explicit ``query`` is already set or no ``theme`` is provided,
    so corpus-first and query-first runs are unaffected. When a theme is given,
    the QueryPlannerAgent produces the query and sources; on any planning failure
    the theme is used verbatim with the default sources so the run still proceeds.

    Args:
        state: The orchestration state; reads ``query`` and ``theme``.

    Returns:
        A state update with the generated ``query``/``sources`` and a
        ``stats['query_generation']`` summary, or an empty dict when skipped.
    """
    if state.get("query"):
        return {}
    theme = state.get("theme")
    if not theme:
        return {}

    from ingestion.services import DEFAULT_SOURCES

    try:
        from agents.query_planner import QueryPlannerAgent

        plan = QueryPlannerAgent().plan(theme)
        query = plan.query
        sources = plan.sources or list(DEFAULT_SOURCES)
        reasoning = plan.reasoning
    except Exception:
        query = theme
        sources = list(DEFAULT_SOURCES)
        reasoning = [f"Query planning failed; using the theme verbatim: {theme!r}."]

    return {
        "query": query,
        "sources": sources,
        "stats": {
            "query_generation": {
                "theme": theme,
                "query": query,
                "sources": sources,
                "reasoning": reasoning,
            }
        },
    }


def ingestion_node(state: OrchestrationState) -> dict:
    """Optional first stage: ingest a query's results into the project corpus.

    No-op when no `query` is given, so the gap_detection/feasibility graphs and
    corpus-first runs are unaffected. On success it records the ingested
    document ids so `mapping_node` can scope the map to exactly this query.
    """
    query = state.get("query")
    if not query:
        return {}

    from agents.tools_research import run_ingestion

    result = run_ingestion(
        state["project_id"],
        query,
        sources=state.get("sources"),
        limit=state.get("limit"),
    )
    document_ids = result.pop("document_ids")
    return {
        "ingested_document_ids": document_ids,
        "stats": {"ingestion": result},
    }


def mapping_node(state: OrchestrationState, config=None) -> dict:
    from agents.tools_research import run_mapping
    from mapping.models import MappingJob

    job_id = state.get("mapping_job_id")
    if job_id is None:
        document_ids = state.get("ingested_document_ids")
        document_filter = {"document_ids": document_ids} if document_ids else {}
        job = MappingJob.objects.create(
            project_id=state["project_id"],
            status=MappingJob.Status.PENDING,
            document_filter=document_filter,
        )
        job_id = job.id
        _bind_run_job(config, mapping_job_id=job_id)

    stats = run_mapping(job_id)
    return {"mapping_job_id": job_id, "stats": {"mapping": stats}}


def gap_detection_node(state: OrchestrationState, config=None) -> dict:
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
        _bind_run_job(config, gap_detection_job_id=job_id)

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
