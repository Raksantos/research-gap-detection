from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from gaps.models import Gap

from feasibility.services.common import TIER_TO_SCORE, gap_terms

if TYPE_CHECKING:
    from agents.llm import LLMGateway


_SYSTEM = """Given a research gap, classify the maturity of the techniques it requires as one of: low, med, high.
- low: techniques are well established, widely adopted, and stable
- med: techniques exist but are recent, niche, or still evolving
- high: techniques are experimental, immature, or largely unproven
Output JSON: {"tier": "low|med|high", "rationale": "<short reason>"}"""


class TierEstimate(NamedTuple):
    tier: str
    score: float
    rationale: str
    raw: dict[str, Any]
    cached: bool


def estimate_maturity(
    gap: Gap, gateway: LLMGateway, *, force_refresh: bool = False
) -> TierEstimate:
    user = (
        f"Gap type: {gap.type}\n"
        f"Summary: {gap.summary or ''}\n"
        f"Rationale: {gap.rationale or ''}\n"
        f"Terms: {', '.join(gap_terms(gap))}"
    )
    parsed, cached = gateway.chat_json(
        kind="feasibility-maturity",
        system=_SYSTEM,
        user=user,
        force_refresh=force_refresh,
    )
    tier = str(parsed.get("tier", "med")).lower()
    if tier not in TIER_TO_SCORE:
        tier = "med"
    return TierEstimate(
        tier=tier,
        score=TIER_TO_SCORE[tier],
        rationale=str(parsed.get("rationale", "")),
        raw=parsed,
        cached=cached,
    )
