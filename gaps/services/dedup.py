"""Semantic deduplication of candidate gaps.

Near-duplicate gaps (the same opportunity surfaced through two overlapping entity
pairs, or rephrased) are merged by the cosine similarity of their summary
embeddings, keeping the best-supported one. This runs as an optional post-step of
the detection pipeline so the deterministic detection is unchanged and tests can
inject a fake embedder (or skip it by passing none).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from gaps.models import Gap
from mapping.services.embed import Embedder

log = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.92


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors, 0.0 when either is empty or zero."""
    num = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return num / (na * nb)


def _quality_key(gap: Gap) -> tuple[float, int, int]:
    """Rank a gap within a duplicate cluster: rarer, better-supported, older wins."""
    return (gap.rarity_score, gap.support_count, -gap.id)


def duplicate_gap_ids(
    gaps: Sequence[Gap], embedder: Embedder, *, threshold: float = DEFAULT_THRESHOLD
) -> set[int]:
    """Identify near-duplicate gaps to drop, keeping the best of each cluster.

    Args:
        gaps: The candidate gaps to deduplicate (only those with a summary).
        embedder: An embedder used to encode the gap summaries.
        threshold: Minimum cosine similarity for two gaps to be duplicates.

    Returns:
        The set of gap ids that should be removed.
    """
    candidates = [g for g in gaps if (g.summary or "").strip()]
    if len(candidates) < 2:
        return set()
    vectors = embedder.encode([g.summary for g in candidates])
    kept: list[int] = []
    drop: set[int] = set()
    for i, gap in enumerate(candidates):
        match = next(
            (j for j in kept if _cosine(vectors[i], vectors[j]) >= threshold), None
        )
        if match is None:
            kept.append(i)
        elif _quality_key(gap) > _quality_key(candidates[match]):
            drop.add(candidates[match].id)
            kept.remove(match)
            kept.append(i)
        else:
            drop.add(gap.id)
    return drop


def deduplicate_job_gaps(
    job, embedder: Embedder, *, threshold: float = DEFAULT_THRESHOLD
) -> int:
    """Delete near-duplicate gaps of a job in place.

    Args:
        job: The gap-detection job whose gaps are deduplicated.
        embedder: An embedder used to encode the gap summaries.
        threshold: Minimum cosine similarity for two gaps to be duplicates.

    Returns:
        The number of gaps removed.
    """
    gaps = list(Gap.objects.filter(job=job))
    to_drop = duplicate_gap_ids(gaps, embedder, threshold=threshold)
    if to_drop:
        Gap.objects.filter(id__in=to_drop).delete()
        log.info(
            "dedup removed %d near-duplicate gap(s) from job=%s", len(to_drop), job.id
        )
    return len(to_drop)
