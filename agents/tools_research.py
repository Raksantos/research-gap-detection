from __future__ import annotations

from typing import Any

from agents.tools import ToolRegistry


def run_ingestion(
    project_id: int,
    query: str,
    sources: list[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Ingest a query's results into the project corpus and return the ids of
    the Documents that match the query, so the mapping run can be scoped to
    exactly this query (the project corpus is cumulative across runs).

    Resolved by (source, external_id) of the returned documents rather than the
    ingestion-job link, because persistence only tags the *first* job to pull a
    document in — overlapping docs from earlier queries would be missed.
    """
    from django.db.models import Q

    from ingestion.models import Document
    from ingestion.services import DEFAULT_LIMIT, DEFAULT_SOURCES, SearchRequest, run_search
    from projects.models import Project

    project = Project.objects.get(pk=project_id)
    req = SearchRequest(
        query=query,
        project=project,
        sources=list(sources) if sources else list(DEFAULT_SOURCES),
        limit=limit or DEFAULT_LIMIT,
        persist=True,
    )
    result = run_search(req)

    keys = {(d.source, d.external_id) for d in result.documents}
    document_ids: list[int] = []
    if keys:
        q = Q()
        for source, external_id in keys:
            q |= Q(source=source, external_id=external_id)
        document_ids = list(
            Document.objects.filter(q).values_list("id", flat=True)
        )

    return {
        "persisted": result.persisted,
        "per_source_counts": result.per_source_counts,
        "document_ids": document_ids,
    }


def run_mapping(mapping_job_id: int) -> dict[str, Any]:
    """Run the research-space mapping pipeline for an existing mapping job:
    embed documents, cluster topics, extract entities (methods/datasets/tasks),
    and build the co-occurrence graph. Returns the job status and stats."""
    from mapping.tasks import execute_mapping_job

    return execute_mapping_job(mapping_job_id)


def run_gap_detection(
    gap_detection_job_id: int, max_gaps: int | None = None
) -> dict[str, Any]:
    """Run the gap-detection pipeline for an existing gap-detection job: rarity
    of entity combinations, future-work/limitation phrase extraction, LLM
    classification, and gap persistence with evidence. Returns job status and
    stats."""
    from gaps.tasks import execute_gap_detection_job

    return execute_gap_detection_job(gap_detection_job_id, max_gaps=max_gaps)


def run_feasibility(
    gap_detection_job_id: int, max_gaps: int | None = None
) -> dict[str, Any]:
    """Assess feasibility for the gaps of a gap-detection job across the six
    dimensions (dataset, benchmark, framework, cost, complexity, maturity).
    Returns the number of gaps assessed."""
    from feasibility.services.pipeline import (
        build_ollama,
        run_feasibility_assessment,
    )

    assessments = run_feasibility_assessment(
        gap_detection_job_id, max_gaps=max_gaps, ollama=build_ollama(None)
    )
    return {
        "gap_detection_job_id": gap_detection_job_id,
        "assessed_count": len(assessments),
    }


def run_prioritization(
    gap_detection_job_id: int, top_n: int | None = None
) -> dict[str, Any]:
    """Rank the gaps of a gap-detection job by feasibility-aware priority,
    persisting Gap.priority_rank. Returns how many gaps were ranked."""
    from agents.prioritizer import PrioritizerAgent
    from gaps.models import GapDetectionJob

    job = GapDetectionJob.objects.get(pk=gap_detection_job_id)
    items = PrioritizerAgent().rank_job(job, top_n=top_n)
    return {"gap_detection_job_id": gap_detection_job_id, "ranked": len(items)}


def run_explanation(gap_detection_job_id: int) -> dict[str, Any]:
    """Build the auditable, evidence-grounded report for a gap-detection job
    (the paper's final 'Explanation' stage) and return a compact digest:
    confidence summary, operational metrics, and the top-ranked gap ids."""
    from gaps.models import GapDetectionJob
    from gaps.services.report import report_digest

    job = GapDetectionJob.objects.get(pk=gap_detection_job_id)
    return report_digest(job)


def build_research_tools() -> ToolRegistry:
    """A registry of the deterministic pipelines exposed as agent tools."""
    registry = ToolRegistry()
    registry.add_function(run_ingestion)
    registry.add_function(run_mapping)
    registry.add_function(run_gap_detection)
    registry.add_function(run_feasibility)
    registry.add_function(run_prioritization)
    registry.add_function(run_explanation)
    return registry
