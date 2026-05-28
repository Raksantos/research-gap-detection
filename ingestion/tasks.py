from __future__ import annotations

import logging
from typing import Any

from celery import shared_task
from django.utils import timezone

from ingestion.filters import DocumentFilter
from ingestion.models import IngestionJob
from ingestion.services import SearchRequest, run_search

log = logging.getLogger(__name__)


@shared_task(name="ingestion.run_ingestion_job", bind=True)
def run_ingestion_job(self, job_id: int) -> dict[str, Any]:
    """Run the corpus search for an existing IngestionJob, then persist."""
    job = IngestionJob.objects.select_related("project").get(pk=job_id)
    job.status = IngestionJob.Status.RUNNING
    job.save(update_fields=["status"])

    params = job.params or {}
    doc_filter = DocumentFilter(
        year_min=params.get("year_min"),
        year_max=params.get("year_max"),
        require_abstract=params.get("require_abstract", False),
    )
    req = SearchRequest(
        query=job.query,
        project=job.project,
        sources=list(job.sources or []),
        limit=job.limit,
        dedupe=params.get("dedupe", True),
        persist=True,
        doc_filter=doc_filter,
    )

    try:
        result = run_search(req, job=job)
    except Exception as exc:
        job.status = IngestionJob.Status.FAILED
        job.error = str(exc)
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "error", "finished_at"])
        log.exception("ingestion job %s failed", job_id)
        raise

    job.status = IngestionJob.Status.SUCCESS
    job.result_count = len(result.documents)
    job.stats = {
        "per_source_counts": result.per_source_counts,
        "filtered_out": result.filtered_out,
        "duplicates_collapsed": result.duplicates_collapsed,
        "persisted": result.persisted,
    }
    job.finished_at = timezone.now()
    job.save(update_fields=["status", "result_count", "stats", "finished_at"])
    return {"job_id": job.id, "status": job.status, "stats": job.stats}
