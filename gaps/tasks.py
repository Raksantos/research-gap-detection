from __future__ import annotations

import logging
import os
from typing import Any

from celery import shared_task

from gaps.models import GapDetectionJob
from gaps.services.llm_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    OllamaClient,
)
from gaps.services.pipeline import run_gap_detection_pipeline
from gaps.services.rarity import RarityConfig

log = logging.getLogger(__name__)


def _build_ollama(model: str | None) -> OllamaClient:
    base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    chosen_model = (
        model or os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
    )
    timeout = float(
        os.environ.get("OLLAMA_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
    )
    return OllamaClient(
        base_url=base_url, model=chosen_model, timeout_seconds=timeout
    )


def execute_gap_detection_job(
    job_id: int,
    llm_model: str | None = None,
    rarity_threshold: float | None = None,
    max_gaps: int | None = None,
) -> dict[str, Any]:
    """Run the gap-detection pipeline for an existing job, synchronously.

    Plain function so both the Celery task and the agent tool layer can call it
    inline (the agent graph must not enqueue sub-tasks).
    """
    job = GapDetectionJob.objects.select_related("mapping_job").get(pk=job_id)
    ollama = _build_ollama(llm_model)
    # NOTE: `rarity_threshold` is accepted on the contract for a future
    # early-stop knob but is not wired into RarityConfig yet — current
    # filtering is structural (min_individual/max_pair).
    _ = rarity_threshold
    run_gap_detection_pipeline(
        job,
        job.mapping_job,
        ollama,
        rarity_config=RarityConfig(),
        max_gaps=max_gaps,
    )
    job.refresh_from_db()
    return {"job_id": job.id, "status": job.status, "stats": job.stats}


@shared_task(name="gaps.run_gap_detection_job", bind=True)
def run_gap_detection_job(
    self,
    job_id: int,
    llm_model: str | None = None,
    rarity_threshold: float | None = None,
    max_gaps: int | None = None,
) -> dict[str, Any]:
    """Execute the gap-detection pipeline for an existing GapDetectionJob."""
    return execute_gap_detection_job(job_id, llm_model, rarity_threshold, max_gaps)
