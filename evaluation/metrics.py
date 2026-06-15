"""Ranking-quality metrics for the evaluation harness (paper Section VIII.B).

Rank correlations are delegated to ``scipy.stats`` because the system's scores
are tie-heavy by construction (``support_count`` is a small capped integer,
expert ``relevance`` is 1-5): the textbook Spearman ``1 - 6 sum(d^2)/n(n^2-1)``
formula is only correct for distinct ranks, while ``scipy`` applies the
tie-corrected (average-rank Pearson / tau-b) definitions and returns p-values,
which matter given the small samples an expert can realistically label.

Every function returns ``None`` rather than ``nan`` when a metric is undefined
(fewer than two points, a constant input, or an empty relevant set), so callers
can serialize the result and tell "undefined" apart from a real zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy import stats


def _clean(value: float) -> float | None:
    return None if value is None or math.isnan(value) else float(value)


def _has_variance(values: Sequence[float]) -> bool:
    return len(set(values)) > 1


def spearman(
    x: Sequence[float], y: Sequence[float]
) -> tuple[float | None, float | None]:
    """Spearman rank correlation (tie-corrected) and its two-sided p-value."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if len(x) < 2 or not _has_variance(x) or not _has_variance(y):
        return None, None
    result = stats.spearmanr(x, y)
    return _clean(result.statistic), _clean(result.pvalue)


def kendall_tau(
    x: Sequence[float], y: Sequence[float]
) -> tuple[float | None, float | None]:
    """Kendall's tau-b (tie-corrected) and its two-sided p-value."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if len(x) < 2 or not _has_variance(x) or not _has_variance(y):
        return None, None
    result = stats.kendalltau(x, y)
    return _clean(result.statistic), _clean(result.pvalue)


def precision_at_k(
    ranked_ids: Sequence[int], relevant_ids: set[int], k: int
) -> float | None:
    """Fraction of the top-k that is relevant.

    Divides by the actual number of items considered (``min(k, len)``) so a
    ranking shorter than ``k`` is not penalised for missing slots.
    """
    if k <= 0 or not ranked_ids or not relevant_ids:
        return None
    top = ranked_ids[:k]
    hits = sum(1 for gid in top if gid in relevant_ids)
    return hits / len(top)


def recall_at_k(
    ranked_ids: Sequence[int], relevant_ids: set[int], k: int
) -> float | None:
    """Fraction of all relevant items recovered within the top-k."""
    if k <= 0 or not relevant_ids:
        return None
    hits = sum(1 for gid in ranked_ids[:k] if gid in relevant_ids)
    return hits / len(relevant_ids)


def average_precision(
    ranked_ids: Sequence[int], relevant_ids: set[int]
) -> float | None:
    """Average precision over the full ranking (the per-query term of MAP)."""
    if not relevant_ids:
        return None
    hits = 0
    cumulative = 0.0
    for index, gid in enumerate(ranked_ids, start=1):
        if gid in relevant_ids:
            hits += 1
            cumulative += hits / index
    return cumulative / len(relevant_ids)


def ndcg_at_k(
    ranked_ids: Sequence[int], gains: dict[int, float], k: int
) -> float | None:
    """Normalised discounted cumulative gain using graded relevance as gain."""
    if k <= 0 or not gains:
        return None
    positive = [g for g in gains.values() if g > 0]
    if not positive:
        return None

    def dcg(order: Sequence[int]) -> float:
        return sum(
            gains.get(gid, 0.0) / math.log2(rank + 1)
            for rank, gid in enumerate(order[:k], start=1)
        )

    ideal_order = sorted(gains, key=lambda gid: gains[gid], reverse=True)
    ideal = dcg(ideal_order)
    if ideal == 0:
        return None
    return dcg(ranked_ids) / ideal
