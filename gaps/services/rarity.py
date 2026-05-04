from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

from django.db.models import Count

from ingestion.models import Document
from mapping.models import CoOccurrence, DocumentEntity, Entity, MappingJob


DEFAULT_MIN_INDIVIDUAL = 3
DEFAULT_MAX_PAIR = 2
DEFAULT_ALLOWED_TYPES: tuple[tuple[str, str], ...] = (
    (Entity.Type.METHOD, Entity.Type.TASK),
    (Entity.Type.METHOD, Entity.Type.DATASET),
)


class RarePair(NamedTuple):
    entity_a_id: int
    entity_b_id: int
    entity_a_type: str
    entity_b_type: str
    rarity_score: float
    pair_count: int
    support_doc_ids: list[int]


@dataclass(frozen=True)
class RarityConfig:
    min_individual: int = DEFAULT_MIN_INDIVIDUAL
    max_pair: int = DEFAULT_MAX_PAIR
    allowed_pair_types: tuple[tuple[str, str], ...] = DEFAULT_ALLOWED_TYPES


def _normalize_allowed(
    allowed: Iterable[tuple[str, str]],
) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for a, b in allowed:
        out.add((a, b))
        out.add((b, a))
    return out


def _entity_counts(doc_ids: list[int]) -> dict[int, int]:
    rows = (
        DocumentEntity.objects.filter(document_id__in=doc_ids)
        .values("entity_id")
        .annotate(c=Count("document_id", distinct=True))
        .values_list("entity_id", "c")
    )
    return {entity_id: count for entity_id, count in rows}


def _support_doc_ids(
    doc_ids: list[int], entity_a_id: int, entity_b_id: int
) -> list[int]:
    return list(
        Document.objects.filter(id__in=doc_ids, entities=entity_a_id)
        .filter(entities=entity_b_id)
        .values_list("id", flat=True)
        .distinct()
    )


def _npmi(p_a: float, p_b: float, p_ab: float) -> float:
    """Normalized Pointwise Mutual Information in [-1, 1]."""
    if p_ab <= 0 or p_a <= 0 or p_b <= 0:
        return -1.0
    pmi = math.log(p_ab / (p_a * p_b))
    denom = -math.log(p_ab)
    if denom == 0:
        return 0.0
    return pmi / denom


def compute_rare_pairs(
    mapping_job: MappingJob,
    config: RarityConfig | None = None,
) -> list[RarePair]:
    """Find rare-but-plausible entity pairs in a mapping job's co-occurrence graph.

    A pair (a, b) is rare-but-plausible when:
      - both a and b individually appear in >= min_individual documents,
      - they co-occur in <= max_pair documents,
      - their types match an allowed combination.

    Score is (1 - NPMI(a, b)) / 2, in [0, 1]; higher = rarer.
    """
    cfg = config or RarityConfig()
    doc_ids = list((mapping_job.document_filter or {}).get("document_ids") or [])
    if not doc_ids:
        return []

    n_docs = len(doc_ids)
    counts = _entity_counts(doc_ids)
    allowed = _normalize_allowed(cfg.allowed_pair_types)

    edges = CoOccurrence.objects.filter(job=mapping_job).select_related(
        "entity_a", "entity_b"
    )

    pairs: list[RarePair] = []
    for edge in edges:
        ta, tb = edge.entity_a.type, edge.entity_b.type
        if (ta, tb) not in allowed:
            continue
        ca = counts.get(edge.entity_a_id, 0)
        cb = counts.get(edge.entity_b_id, 0)
        cab = edge.weight
        if ca < cfg.min_individual or cb < cfg.min_individual:
            continue
        if cab > cfg.max_pair:
            continue
        npmi = _npmi(ca / n_docs, cb / n_docs, cab / n_docs)
        rarity = (1.0 - npmi) / 2.0
        support = _support_doc_ids(doc_ids, edge.entity_a_id, edge.entity_b_id)
        pairs.append(
            RarePair(
                entity_a_id=edge.entity_a_id,
                entity_b_id=edge.entity_b_id,
                entity_a_type=ta,
                entity_b_type=tb,
                rarity_score=rarity,
                pair_count=cab,
                support_doc_ids=support,
            )
        )

    pairs.sort(key=lambda p: (-p.rarity_score, -p.pair_count))
    return pairs
