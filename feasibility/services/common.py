from __future__ import annotations

from collections.abc import Iterable

from gaps.models import Gap
from mapping.models import Entity


DEFAULT_WEIGHTS = {
    "dataset": 0.2,
    "benchmark": 0.2,
    "framework": 0.2,
    "cost": 0.2,
    "complexity": 0.2,
    "maturity": 0.2,
}

TIER_TO_SCORE = {"low": 1.0, "med": 0.5, "high": 0.1}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    merged = dict(DEFAULT_WEIGHTS)
    if weights:
        for key, value in weights.items():
            if key not in merged:
                raise ValueError(f"unknown weight {key!r}")
            if value < 0:
                raise ValueError(f"weight {key!r} must be non-negative")
            merged[key] = float(value)
    total = sum(merged.values())
    if total <= 0:
        raise ValueError("at least one weight must be greater than zero")
    return {key: value / total for key, value in merged.items()}


def gap_entities(gap: Gap) -> list[Entity]:
    return [e for e in (gap.entity_a, gap.entity_b) if e is not None]


def topic_keywords(gap: Gap) -> list[str]:
    if gap.topic_id and isinstance(gap.topic.keywords, list):
        return [str(k) for k in gap.topic.keywords[:5] if str(k).strip()]
    return []


def gap_terms(gap: Gap) -> list[str]:
    terms = [entity.name for entity in gap_entities(gap)]
    terms.extend(topic_keywords(gap))
    if gap.summary:
        terms.append(gap.summary)
    seen: set[str] = set()
    compact: list[str] = []
    for term in terms:
        normalized = term.strip().lower()
        if normalized and normalized not in seen:
            compact.append(term.strip())
            seen.add(normalized)
    return compact


def names_by_type(entities: Iterable[Entity], type_: str) -> list[str]:
    return [entity.name for entity in entities if entity.type == type_]
