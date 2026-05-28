from __future__ import annotations

from typing import Any, NamedTuple

from gaps.models import Gap
from gaps.services.llm_client import OllamaClient

from feasibility.services.common import gap_terms


_SYSTEM = """Explain the feasibility score for a research gap in at most 120 words.
Use the evidence and scores provided. Do not invent datasets, benchmarks, or frameworks.
Output JSON: {"justification": "<single paragraph>"}"""


class JustificationResult(NamedTuple):
    justification: str
    raw: dict[str, Any]
    cached: bool


def justify_assessment(
    gap: Gap,
    ollama: OllamaClient,
    *,
    scores: dict[str, float],
    matched_datasets: list[dict],
    matched_benchmarks: list[dict],
    matched_frameworks: list[dict],
    cost_tier: str,
    complexity_tier: str,
    maturity_tier: str = "",
    force_refresh: bool = False,
) -> JustificationResult:
    user = (
        f"Gap summary: {gap.summary or ''}\n"
        f"Gap rationale: {gap.rationale or ''}\n"
        f"Terms: {', '.join(gap_terms(gap))}\n"
        f"Scores: {scores}\n"
        f"Cost tier: {cost_tier}\n"
        f"Complexity tier: {complexity_tier}\n"
        f"Maturity tier: {maturity_tier}\n"
        f"Matched datasets: {matched_datasets}\n"
        f"Matched benchmarks: {matched_benchmarks}\n"
        f"Matched frameworks: {matched_frameworks}"
    )
    parsed, cached = ollama.chat_json(
        kind="feasibility-justification",
        system=_SYSTEM,
        user=user,
        force_refresh=force_refresh,
    )
    return JustificationResult(
        justification=str(parsed.get("justification", "")),
        raw=parsed,
        cached=cached,
    )
