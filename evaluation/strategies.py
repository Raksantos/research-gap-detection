"""Ranking strategies compared by the evaluation harness (paper Section VIII.C).

Each strategy turns a job's gaps into a ``{gap_id: score}`` map (higher score =
higher priority). They are pure and in-memory: none of them touch
``Gap.priority_rank`` or any persisted row, so running an evaluation never
clobbers the real prioritization produced by the pipeline.

The set covers the full system plus the baselines/ablations named in the paper:

* ``full_system``     - the system under test (the real prioritizer weighting).
* ``retrieval_only``  - a *proxy* for the retrieval-only baseline. A true
                        retrieval baseline produces no gaps at all, so we
                        operationalise it as ranking the detected gaps by raw
                        corpus support (frequency), i.e. no rarity, feasibility,
                        or LLM reasoning.
* ``no_feasibility``  - ablation: the real prioritizer with the feasibility term
                        removed and the remaining weights renormalised.
* ``no_prioritization`` - ablation: the gap-detection output order (by rarity),
                        i.e. the ordering before the prioritization agent runs.

``single_agent`` (a single-prompt LLM baseline, the fourth name in Section
VIII.C) is intentionally deferred: it requires an LLM call and a dedicated
prompt, so it is registered in ``DEFERRED_STRATEGIES`` rather than silently
dropped.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from django.core.exceptions import ObjectDoesNotExist

from agents.prioritizer import priority_score
from gaps.models import Gap

ScoreMap = dict[int, float]
Strategy = Callable[[Sequence[Gap]], ScoreMap]


def _feasibility(gap: Gap) -> float:
    try:
        assessment = gap.feasibility_assessment
    except ObjectDoesNotExist:
        return 0.0
    return assessment.overall_score if assessment is not None else 0.0


def full_system(gaps: Sequence[Gap]) -> ScoreMap:
    return {
        gap.id: priority_score(_feasibility(gap), gap.rarity_score, gap.support_count)
        for gap in gaps
    }


def retrieval_only(gaps: Sequence[Gap]) -> ScoreMap:
    return {gap.id: float(gap.support_count) for gap in gaps}


def no_feasibility(gaps: Sequence[Gap]) -> ScoreMap:
    weights = {"feasibility": 0.0, "rarity": 0.35, "support": 0.10}
    return {
        gap.id: priority_score(
            _feasibility(gap), gap.rarity_score, gap.support_count, weights=weights
        )
        for gap in gaps
    }


def no_prioritization(gaps: Sequence[Gap]) -> ScoreMap:
    return {gap.id: float(gap.rarity_score) for gap in gaps}


STRATEGIES: dict[str, Strategy] = {
    "full_system": full_system,
    "retrieval_only": retrieval_only,
    "no_feasibility": no_feasibility,
    "no_prioritization": no_prioritization,
}

FULL_SYSTEM = "full_system"

DEFERRED_STRATEGIES: dict[str, str] = {
    "single_agent": (
        "single-prompt LLM baseline (paper Section VIII.C); requires an LLM call "
        "and dedicated prompt, not yet implemented"
    ),
}


def order_from_scores(scores: ScoreMap) -> list[int]:
    """Deterministic ranking from a score map: score desc, gap_id asc as tiebreak."""
    return sorted(scores, key=lambda gid: (-scores[gid], gid))
