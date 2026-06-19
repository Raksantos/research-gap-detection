"""Attackability assessment: a deterministic feasible/attackable verdict.

A gap is considered "attackable" when it clears a small set of deterministic
constraints derived from its feasibility scores and research area. The boolean
verdict is authoritative and reproducible; an optional LLM pass adds a
natural-language explanation grounded only in the supplied scores and resources.
"""

from __future__ import annotations

import logging
import os
from typing import Any, NamedTuple

from feasibility.services.common import gap_entities, names_by_type, topic_keywords
from gaps.models import Gap
from mapping.models import Entity

log = logging.getLogger(__name__)

ATTACKABLE_MIN_SCORE_ENV = "FEASIBILITY_ATTACKABLE_MIN_SCORE"
DEFAULT_ATTACKABLE_MIN_SCORE = 0.5


class Attackability(NamedTuple):
    """Outcome of an attackability assessment."""

    is_attackable: bool
    reasoning: str
    area_constraints: dict[str, Any]
    reasoning_steps: list[str]


def _min_score() -> float:
    """Return the minimum overall score for a gap to be attackable.

    Returns:
        The threshold from ``FEASIBILITY_ATTACKABLE_MIN_SCORE`` or the default.
    """
    raw = os.environ.get(ATTACKABLE_MIN_SCORE_ENV, "").strip()
    if not raw:
        return DEFAULT_ATTACKABLE_MIN_SCORE
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_ATTACKABLE_MIN_SCORE


def derive_area_constraints(gap: Gap) -> dict[str, Any]:
    """Derive the research-area constraints a gap must satisfy.

    Args:
        gap: The gap whose entities and topic define its area.

    Returns:
        A dict of the gap's methods, datasets, tasks, metrics, and topic
        keywords used to judge whether the gap is grounded in a known area.
    """
    entities = gap_entities(gap)
    return {
        "methods": names_by_type(entities, Entity.Type.METHOD),
        "datasets": names_by_type(entities, Entity.Type.DATASET),
        "tasks": names_by_type(entities, Entity.Type.TASK),
        "metrics": names_by_type(entities, Entity.Type.METRIC),
        "topic_keywords": topic_keywords(gap),
    }


def assess_attackability(
    gap: Gap,
    *,
    scores: dict[str, float],
    complexity_tier: str,
    matched_datasets: list[dict],
    matched_benchmarks: list[dict],
    matched_frameworks: list[dict],
    gateway: Any | None = None,
    force_refresh: bool = False,
) -> Attackability:
    """Decide whether a gap is feasible to attack and explain why.

    The deterministic rule marks a gap attackable when its overall feasibility
    clears the threshold, a dataset or benchmark is available, the estimated
    complexity is not high, and the gap is grounded in a known research area.

    Args:
        gap: The gap under assessment.
        scores: Per-dimension scores plus an ``overall`` key.
        complexity_tier: Estimated complexity tier (``low``/``med``/``high``).
        matched_datasets: Datasets matched during research.
        matched_benchmarks: Benchmarks matched during research.
        matched_frameworks: Frameworks matched during research.
        gateway: Optional LLM gateway used to generate the explanation; when
            omitted a deterministic explanation is produced.
        force_refresh: When ``True``, bypass the explanation cache.

    Returns:
        An :class:`Attackability` with the verdict, an explanation, the derived
        area constraints, and the deterministic reasoning trace.
    """
    min_score = _min_score()
    overall = float(scores.get("overall", 0.0))
    has_data = bool(matched_datasets) or bool(matched_benchmarks)
    has_framework = bool(matched_frameworks)
    complexity_ok = complexity_tier != "high"
    area_constraints = derive_area_constraints(gap)
    area_grounded = any(
        area_constraints[key] for key in ("methods", "datasets", "tasks")
    )

    is_attackable = (
        overall >= min_score and has_data and complexity_ok and area_grounded
    )

    reasoning_steps = [
        f"Overall feasibility {overall:.2f} vs threshold {min_score:.2f}: "
        f"{'pass' if overall >= min_score else 'fail'}.",
        f"Dataset or benchmark available: {has_data}.",
        f"Open-source framework available: {has_framework}.",
        f"Complexity tier '{complexity_tier}' acceptable: {complexity_ok}.",
        f"Grounded in a known research area: {area_grounded}.",
        f"Verdict: {'attackable' if is_attackable else 'not yet attackable'}.",
    ]

    reasoning = _explain(
        gap,
        is_attackable=is_attackable,
        scores=scores,
        complexity_tier=complexity_tier,
        matched_datasets=matched_datasets,
        matched_benchmarks=matched_benchmarks,
        matched_frameworks=matched_frameworks,
        area_constraints=area_constraints,
        reasoning_steps=reasoning_steps,
        gateway=gateway,
        force_refresh=force_refresh,
    )
    return Attackability(
        is_attackable=is_attackable,
        reasoning=reasoning,
        area_constraints=area_constraints,
        reasoning_steps=reasoning_steps,
    )


def _explain(
    gap: Gap,
    *,
    is_attackable: bool,
    scores: dict[str, float],
    complexity_tier: str,
    matched_datasets: list[dict],
    matched_benchmarks: list[dict],
    matched_frameworks: list[dict],
    area_constraints: dict[str, Any],
    reasoning_steps: list[str],
    gateway: Any | None,
    force_refresh: bool,
) -> str:
    """Produce a natural-language explanation for the verdict.

    Args:
        gap: The gap under assessment.
        is_attackable: The deterministic verdict.
        scores: Per-dimension and overall scores.
        complexity_tier: Estimated complexity tier.
        matched_datasets: Datasets matched during research.
        matched_benchmarks: Benchmarks matched during research.
        matched_frameworks: Frameworks matched during research.
        area_constraints: The derived area constraints.
        reasoning_steps: The deterministic reasoning trace (fallback text).
        gateway: Optional LLM gateway for an explanation.
        force_refresh: When ``True``, bypass the explanation cache.

    Returns:
        The LLM explanation when available, otherwise the joined deterministic
        reasoning steps.
    """
    fallback = " ".join(reasoning_steps)
    if gateway is None:
        return fallback
    try:
        from agents.guardrails import validate_output
        from agents.prompts import ATTACKABILITY_SYSTEM
        from agents.schemas import AttackabilityModel

        user = (
            f"Gap summary: {gap.summary or ''}\n"
            f"Scores: {scores}\n"
            f"Complexity tier: {complexity_tier}\n"
            f"Area constraints: {area_constraints}\n"
            f"Matched datasets: {matched_datasets}\n"
            f"Matched benchmarks: {matched_benchmarks}\n"
            f"Matched frameworks: {matched_frameworks}\n"
            f"Deterministic verdict: "
            f"{'attackable' if is_attackable else 'not attackable'}"
        )
        parsed, _ = gateway.chat_json(
            kind="feasibility-attackability",
            system=ATTACKABILITY_SYSTEM,
            user=user,
            force_refresh=force_refresh,
        )
        model = validate_output(AttackabilityModel, parsed)
        return model.attackable_reasoning or fallback
    except Exception:
        log.warning("attackability explanation failed for gap=%s", gap.id)
        return fallback
