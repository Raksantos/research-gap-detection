"""Celery task and inline entry point for the research-space mapping pipeline."""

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
    """Resolve the documents a mapping job should operate on.

    Args:
        project_id: The owning project id.
        document_filter: Filter spec with optional ``document_ids``, ``sources``
            (or a legacy single ``source`` string), and ``limit``.

    Returns:
        The matching documents ordered by id, limited when a ``limit`` is set.
    """
    qs = Document.objects.filter(projects=project_id)
    document_ids = document_filter.get("document_ids")
    if document_ids:
        qs = qs.filter(id__in=document_ids)
    sources = document_filter.get("sources")
    if sources is None:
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

    Implemented as a plain function so both the Celery task and the agent tool
    layer can call it inline; the agent graph must not enqueue sub-tasks. A
    re-entrancy guard skips a job already in progress so a standalone task and an
    agent run cannot execute the same job concurrently.

    Args:
        job_id: The MappingJob primary key.
        model_name: Sentence-transformer model name for embeddings.
        min_topic_size: Minimum cluster size for BERTopic.
        top_n_words: Number of keywords to keep per topic.

    Returns:
        A dict with ``job_id``, ``status``, and ``stats``; ``skipped`` is True
        when the guard short-circuits an already-running job.

    Raises:
        ValueError: If no documents match the job filter.
    """
    job = MappingJob.objects.get(pk=job_id)
    if job.status == MappingJob.Status.RUNNING:
        log.warning("mapping job %s already running; skipping re-entry", job_id)
        return {
            "job_id": job.id,
            "status": job.status,
            "stats": job.stats,
            "skipped": True,
        }

    documents = _resolve_documents(job.project_id, job.document_filter or {})
    if not documents:
        job.status = MappingJob.Status.FAILED
        job.error = "no documents matched the job filter"
        job.save(update_fields=["status", "error"])
        raise ValueError(job.error)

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
    """Celery wrapper that executes the mapping pipeline for a MappingJob.

    Args:
        job_id: The MappingJob primary key.
        model_name: Sentence-transformer model name for embeddings.
        min_topic_size: Minimum cluster size for BERTopic.
        top_n_words: Number of keywords to keep per topic.

    Returns:
        The result of :func:`execute_mapping_job`.
    """
    return execute_mapping_job(job_id, model_name, min_topic_size, top_n_words)
