"""Pydantic schemas describing the JSON contract of every agent prompt.

Each model begins with an optional ``reasoning_steps`` list so the Chain-of-
Thought scaffold used by the agents is captured and auditable. Unknown keys are
ignored and every field has a default, so a small local model that omits a field
degrades gracefully unless strict mode is enabled (see
:mod:`agents.guardrails`).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _CoTModel(BaseModel):
    """Base model carrying the Chain-of-Thought reasoning trace."""

    model_config = ConfigDict(extra="ignore")

    reasoning_steps: list[str] = Field(default_factory=list)


class GapDraftModel(_CoTModel):
    """Writer output for a gap summary and its rationale."""

    summary: str = ""
    rationale: str = ""


class ReviewModel(_CoTModel):
    """Reviewer verdict on a draft."""

    action: str = "rewrite"
    critique: str = ""
    suggested_edits: dict[str, Any] = Field(default_factory=dict)

    @field_validator("action")
    @classmethod
    def _coerce_action(cls, value: Any) -> str:
        """Normalize ``action`` to ``approve``/``rewrite`` (default ``rewrite``)."""
        normalized = str(value).strip().lower()
        return normalized if normalized in {"approve", "rewrite"} else "rewrite"


class FeasibilityJustificationModel(_CoTModel):
    """Writer output justifying a feasibility assessment."""

    justification: str = ""


class ClassificationModel(_CoTModel):
    """Classifier output flagging implicit research gaps in an abstract."""

    has_implicit_gap: bool = False
    gap_phrases: list[dict[str, Any]] = Field(default_factory=list)
    candidate_gap_topics: list[str] = Field(default_factory=list)


class QueryPlanModel(_CoTModel):
    """Query-planner output turning a free-text theme into a search plan."""

    query: str = ""
    sources: list[str] = Field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None


class AttackabilityModel(_CoTModel):
    """Reasoning about whether a gap is feasible/attackable under constraints."""

    is_attackable: bool = False
    attackable_reasoning: str = ""
