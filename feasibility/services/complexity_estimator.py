from __future__ import annotations

from typing import Any, NamedTuple

from gaps.models import Gap
from gaps.services.llm_client import OllamaClient

from feasibility.services.common import TIER_TO_SCORE, gap_terms


_SYSTEM = """Given a research gap, classify implementation complexity as one of: low, med, high.
- low: standard model/library usage with clean public data and common metrics
- med: non-trivial integration, adaptation, annotation, or evaluation design
- high: new infrastructure, scarce data, unstable dependencies, or ambiguous evaluation
Output JSON: {"tier": "low|med|high", "rationale": "<short reason>"}"""


class TierEstimate(NamedTuple):
    tier: str
    score: float
    rationale: str
    raw: dict[str, Any]
    cached: bool


def estimate_complexity(
    gap: Gap, ollama: OllamaClient, *, force_refresh: bool = False
) -> TierEstimate:
    user = (
        f"Gap type: {gap.type}\n"
        f"Summary: {gap.summary or ''}\n"
        f"Rationale: {gap.rationale or ''}\n"
        f"Terms: {', '.join(gap_terms(gap))}"
    )
    parsed, cached = ollama.chat_json(
        kind="feasibility-complexity",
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
