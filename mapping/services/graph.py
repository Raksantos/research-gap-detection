from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations

from django.db import transaction
from django.utils import timezone

from ingestion.models import Document
from mapping.models import CoOccurrence, DocumentEntity, MappingJob

log = logging.getLogger(__name__)


def build_cooccurrences(
    job: MappingJob,
    documents: Iterable[Document],
) -> int:
    """Count entity pairs co-occurring within each document and persist edges."""
    doc_ids = [d.id for d in documents]
    if not doc_ids:
        raise ValueError("no documents to process")

    entities_by_doc: dict[int, list[int]] = defaultdict(list)
    qs = DocumentEntity.objects.filter(document_id__in=doc_ids).values_list(
        "document_id", "entity_id"
    )
    for doc_id, entity_id in qs:
        entities_by_doc[doc_id].append(entity_id)

    weights: dict[tuple[int, int], int] = defaultdict(int)
    contributing_docs = 0
    for entity_ids in entities_by_doc.values():
        unique_sorted = sorted(set(entity_ids))
        if len(unique_sorted) < 2:
            continue
        contributing_docs += 1
        for a, b in combinations(unique_sorted, 2):
            weights[(a, b)] += 1

    edges = [
        CoOccurrence(job=job, entity_a_id=a, entity_b_id=b, weight=w)
        for (a, b), w in weights.items()
    ]

    with transaction.atomic():
        CoOccurrence.objects.bulk_create(edges)
        job.stats = {
            **(job.stats or {}),
            "cooccurrence_edges": len(edges),
            "cooccurrence_documents": len(entities_by_doc),
        }
        job.status = MappingJob.Status.SUCCESS
        job.finished_at = timezone.now()
        job.save(update_fields=["stats", "status", "finished_at"])

    return len(edges)
