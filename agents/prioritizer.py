from __future__ import annotations

from dataclasses import dataclass

from django.db import transaction

from gaps.models import Gap, GapDetectionJob

# Single source of truth for the prioritization weighting (paper Section IV.B.4:
# the factors behind the ranking are preserved so the ordering stays auditable).
# The evaluation harness reuses ``priority_score`` with a modified weight map to
# build the "without feasibility" ablation rather than reimplementing the formula.
DEFAULT_WEIGHTS = {"feasibility": 0.55, "rarity": 0.35, "support": 0.10}

# Support is capped so a handful of supporting documents already saturates the
# term; co-occurrence support beyond this adds no extra priority.
_SUPPORT_CAP = 5


def priority_score(
    feasibility: float,
    rarity_score: float,
    support_count: int,
    *,
    weights: dict[str, float] = DEFAULT_WEIGHTS,
) -> float:
    """Weighted blend of feasibility, rarity, and corpus support.

    Weights are renormalised to sum to 1, so dropping a factor (e.g. setting
    ``feasibility`` to 0 for an ablation) automatically reweights the rest.
    """
    support = min(support_count, _SUPPORT_CAP) / _SUPPORT_CAP
    total = sum(weights.values()) or 1.0
    w = {key: value / total for key, value in weights.items()}
    return (
        w.get("feasibility", 0.0) * feasibility
        + w.get("rarity", 0.0) * rarity_score
        + w.get("support", 0.0) * support
    )


@dataclass(frozen=True)
class PriorityItem:
    gap_id: int
    rank: int
    score: float
    rationale: str


class PrioritizerAgent:
    """Ranks gaps by feasibility first, then rarity and support."""

    def rank_job(
        self,
        job: GapDetectionJob,
        *,
        top_n: int | None = None,
        persist: bool = True,
    ) -> list[PriorityItem]:
        gaps = list(
            Gap.objects.filter(job=job)
            .select_related("feasibility_assessment")
            .order_by("-rarity_score", "-support_count", "id")
        )
        ranked = sorted(gaps, key=self._sort_key, reverse=True)
        if top_n is not None:
            ranked = ranked[:top_n]

        items = [
            PriorityItem(
                gap_id=gap.id,
                rank=index,
                score=round(self._priority_score(gap), 4),
                rationale=self._rationale(gap),
            )
            for index, gap in enumerate(ranked, start=1)
        ]
        if persist:
            self._persist(items)
        return items

    def _sort_key(self, gap: Gap) -> tuple[float, float, int, int]:
        return (self._priority_score(gap), gap.rarity_score, gap.support_count, -gap.id)

    def _priority_score(self, gap: Gap) -> float:
        assessment = getattr(gap, "feasibility_assessment", None)
        feasibility = assessment.overall_score if assessment is not None else 0.0
        return priority_score(feasibility, gap.rarity_score, gap.support_count)

    def _rationale(self, gap: Gap) -> str:
        assessment = getattr(gap, "feasibility_assessment", None)
        if assessment is None:
            return (
                f"rarity={gap.rarity_score:.2f}, support={gap.support_count}, "
                "no feasibility assessment"
            )
        return (
            f"overall={assessment.overall_score:.2f}, rarity={gap.rarity_score:.2f}, "
            f"support={gap.support_count}, cost={assessment.cost_tier}, "
            f"complexity={assessment.complexity_tier}"
        )

    def _persist(self, items: list[PriorityItem]) -> None:
        by_gap_id = {item.gap_id: item.rank for item in items}
        with transaction.atomic():
            for gap in Gap.objects.filter(id__in=by_gap_id):
                gap.priority_rank = by_gap_id[gap.id]
                gap.save(update_fields=["priority_rank"])
