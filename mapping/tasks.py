from __future__ import annotations

import logging
from typing import Any

from celery import shared_task

from ingestion.models import Document
from mapping.models import MappingJob
from mapping.services.cluster import (
    DEFAULT_MIN_TOPIC_SIZE,
    DEFAULT_TOP_KEYWORDS,
    BERTopicClusterer,
)
from mapping.services.embed import DEFAULT_MODEL, SentenceTransformerEmbedder
from mapping.services.pipeline import run_mapping_pipeline

log = logging.getLogger(__name__)


def _resolve_documents(
    project_id: int, document_filter: dict[str, Any]
) -> list[Document]:
    qs = Document.objects.filter(projects=project_id)
    document_ids = document_filter.get("document_ids")
    if document_ids:
        qs = qs.filter(id__in=document_ids)
    sources = document_filter.get("sources")
    if sources is None:
        # Backward-compat: jobs created before multi-source stored a single
        # "source" string. Treat it as a one-element source filter.
        legacy = document_filter.get("source")
        sources = [legacy] if legacy else None
    if sources:
        qs = qs.filter(source__in=sources)
    limit = document_filter.get("limit")
    qs = qs.order_by("id")
    if limit:
        qs = qs[: int(limit)]
    return list(qs)


def execute_mapping_job(
    job_id: int,
    model_name: str = DEFAULT_MODEL,
    min_topic_size: int = DEFAULT_MIN_TOPIC_SIZE,
    top_n_words: int = DEFAULT_TOP_KEYWORDS,
) -> dict[str, Any]:
    """Run the mapping pipeline for an existing MappingJob, synchronously.

    Plain function so both the Celery task and the agent tool layer can call it
    inline (the agent graph must not enqueue sub-tasks).
    """
    job = MappingJob.objects.get(pk=job_id)
    documents = _resolve_documents(job.project_id, job.document_filter or {})
    if not documents:
        job.status = MappingJob.Status.FAILED
        job.error = "no documents matched the job filter"
        job.save(update_fields=["status", "error"])
        raise ValueError(job.error)

    # Record the resolved corpus so per-job entity summaries can scope counts.
    job.document_filter = {
        **(job.document_filter or {}),
        "document_ids": [d.id for d in documents],
    }
    job.save(update_fields=["document_filter"])

    embedder = SentenceTransformerEmbedder(model_name=model_name)
    clusterer = BERTopicClusterer(
        min_topic_size=min_topic_size, top_n_words=top_n_words
    )
    run_mapping_pipeline(job, documents, embedder, clusterer)
    job.refresh_from_db()
    return {"job_id": job.id, "status": job.status, "stats": job.stats}


@shared_task(name="mapping.run_mapping_job", bind=True)
def run_mapping_job(
    self,
    job_id: int,
    model_name: str = DEFAULT_MODEL,
    min_topic_size: int = DEFAULT_MIN_TOPIC_SIZE,
    top_n_words: int = DEFAULT_TOP_KEYWORDS,
) -> dict[str, Any]:
    """Execute the mapping pipeline for an existing MappingJob."""
    return execute_mapping_job(job_id, model_name, min_topic_size, top_n_words)
