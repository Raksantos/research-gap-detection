from __future__ import annotations

import logging
import traceback
from collections.abc import Sequence

from django.utils import timezone

from ingestion.models import Document
from mapping.models import DocumentEmbedding, MappingJob
from mapping.services.cluster import Clusterer, cluster_documents
from mapping.services.embed import Embedder, embed_documents
from mapping.services.extract import EntityMatcher, extract_entities
from mapping.services.graph import build_cooccurrences

log = logging.getLogger(__name__)


def run_mapping_pipeline(
    job: MappingJob,
    documents: Sequence[Document],
    embedder: Embedder,
    clusterer: Clusterer,
    matcher: EntityMatcher | None = None,
) -> MappingJob:
    """Run the full mapping pipeline under a single MappingJob.

    Stages: embed (missing only) → cluster → extract entities → co-occurrences.
    Transitions job to SUCCESS/FAILED and records consolidated stats.
    """
    if not documents:
        raise ValueError("no documents to map")

    job.status = MappingJob.Status.RUNNING
    job.error = ""
    doc_ids = [d.id for d in documents]
    job.document_filter = {
        **(job.document_filter or {}),
        "document_ids": doc_ids,
    }
    job.stats = {**(job.stats or {}), "documents": len(documents)}
    job.save(update_fields=["status", "error", "document_filter", "stats"])

    try:
        already = set(
            DocumentEmbedding.objects.filter(document_id__in=doc_ids).values_list(
                "document_id", flat=True
            )
        )
        missing = [d for d in documents if d.id not in already]
        embedded = embed_documents(missing, embedder) if missing else 0
        job.stats = {**job.stats, "embedded": embedded}
        job.save(update_fields=["stats"])

        cluster_documents(job, documents, clusterer)

        extract_stats = extract_entities(documents, matcher=matcher)
        job.refresh_from_db(fields=["stats"])
        job.stats = {
            **job.stats,
            "entities_new": extract_stats["new_entities"],
            "links_new": extract_stats["new_links"],
        }
        job.save(update_fields=["stats"])

        build_cooccurrences(job, documents)

        job.refresh_from_db(fields=["stats"])
        job.status = MappingJob.Status.SUCCESS
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at"])
    except Exception as exc:
        log.exception("mapping pipeline failed for job=%s", job.id)
        job.status = MappingJob.Status.FAILED
        job.error = f"{exc}\n{traceback.format_exc()}"
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "error", "finished_at"])
        raise

    return job
