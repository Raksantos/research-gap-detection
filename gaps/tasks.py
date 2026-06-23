"""Celery task and inline entry point for the gap-detection pipeline."""

from __future__ import annotations

import logging
from typing import Any

from celery import shared_task

from gaps.models import GapDetectionJob
from gaps.services.llm_client import PROMPT_VERSION
from gaps.services.pipeline import run_gap_detection_pipeline
from gaps.services.rarity import RarityConfig

log = logging.getLogger(__name__)


def _build_agent_drafter(gateway):
    """Build a drafter that routes gap summaries through Writer + Reviewer agents.

    Args:
        gateway: The shared LLM gateway backing the Writer and Reviewer agents.

    Returns:
        A :class:`~gaps.services.pipeline.GapDrafter` that drafts with the Writer
        agent, reviews with the Reviewer agent, applies an approved rewrite, and
        carries the combined Chain-of-Thought reasoning.
    """
    from agents.reviewer import ReviewerAgent
    from agents.writer import WriterAgent
    from gaps.services.pipeline import DraftedGap

    writer = WriterAgent(gateway=gateway)
    reviewer = ReviewerAgent(gateway=gateway)

    def draft(entity_a: str, entity_b: str, quotes: list[str]) -> "DraftedGap":
        drafted = writer.draft_gap_summary(
            entity_a=entity_a, entity_b=entity_b, evidence_quotes=quotes
        )
        review = reviewer.review_gap_draft(
            summary=drafted.summary,
            rationale=drafted.rationale,
            entity_a=entity_a,
            entity_b=entity_b,
            evidence_quotes=quotes,
        )
        summary, rationale = drafted.summary, drafted.rationale
        if review.action == "rewrite":
            edits = review.suggested_edits or {}
            summary = str(edits.get("summary") or summary)
            rationale = str(edits.get("rationale") or rationale)
        return DraftedGap(
            summary=summary,
            rationale=rationale,
            reasoning=[*drafted.reasoning, *review.reasoning],
            review_action=review.action,
        )

    return draft


def execute_gap_detection_job(
    job_id: int,
    llm_model: str | None = None,
    max_gaps: int | None = None,
    *,
    use_agents: bool = False,
    use_dedup: bool = False,
) -> dict[str, Any]:
    """Run the gap-detection pipeline for an existing job, synchronously.

    Implemented as a plain function so both the Celery task and the agent tool
    layer can call it inline; the agent graph must not enqueue sub-tasks. A
    re-entrancy guard skips a job already in progress so a standalone task and an
    agent run cannot execute the same job concurrently.

    Args:
        job_id: The GapDetectionJob primary key.
        llm_model: Optional LLM model override.
        max_gaps: Optional cap on the number of gaps to create.
        use_agents: When True, draft gap summaries via the Writer + Reviewer
            agents instead of a single direct summarization call.

    Returns:
        A dict with ``job_id``, ``status``, and ``stats``; ``skipped`` is True
        when the guard short-circuits an already-running job.
    """
    job = GapDetectionJob.objects.select_related("mapping_job").get(pk=job_id)
    if job.status == GapDetectionJob.Status.RUNNING:
        log.warning("gap-detection job %s already running; skipping re-entry", job_id)
        return {
            "job_id": job.id,
            "status": job.status,
            "stats": job.stats,
            "skipped": True,
        }

    from agents.llm import build_gateway

    gateway = build_gateway(llm_model, prompt_version=PROMPT_VERSION)
    drafter = _build_agent_drafter(gateway) if use_agents else None
    dedup_embedder = None
    if use_dedup:
        from mapping.services.embed import SentenceTransformerEmbedder

        dedup_embedder = SentenceTransformerEmbedder()
    run_gap_detection_pipeline(
        job,
        job.mapping_job,
        gateway,
        rarity_config=RarityConfig(),
        max_gaps=max_gaps,
        drafter=drafter,
        dedup_embedder=dedup_embedder,
    )
    job.refresh_from_db()
    return {"job_id": job.id, "status": job.status, "stats": job.stats}


@shared_task(name="gaps.run_gap_detection_job", bind=True)
def run_gap_detection_job(
    self,
    job_id: int,
    llm_model: str | None = None,
    max_gaps: int | None = None,
) -> dict[str, Any]:
    """Celery wrapper that executes the gap-detection pipeline.

    Args:
        job_id: The GapDetectionJob primary key.
        llm_model: Optional LLM model override.
        max_gaps: Optional cap on the number of gaps to create.

    Returns:
        The result of :func:`execute_gap_detection_job`.
    """
    return execute_gap_detection_job(job_id, llm_model, max_gaps)
