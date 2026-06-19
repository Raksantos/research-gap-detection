"""Reviewer agent: critiques Writer drafts and requests rewrites when weak.

The reviewer uses a Chain-of-Thought prompt and validates output against
:class:`~agents.schemas.ReviewModel`, which coerces an invalid ``action`` to
``rewrite``. An optional ``memory_recall`` hook injects prior review notes.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

from agents.guardrails import env_max_tokens
from agents.llm import LLMGateway
from agents.prompts import REVIEWER_SYSTEM
from agents.schemas import ReviewModel


REVIEWER_PROMPT_VERSION = "agent-reviewer-v1"
AGENT_MAX_TOKENS_ENV = "AGENT_LLM_MAX_TOKENS"

MemoryRecall = Callable[[str], list[str]]


class ReviewResult(NamedTuple):
    """A review verdict with its reasoning trace."""

    action: str
    critique: str
    suggested_edits: dict[str, Any]
    reasoning: list[str]
    raw: dict[str, Any]
    cached: bool


class ReviewerAgent:
    """Reviews Writer outputs and asks for one rewrite when quality is low."""

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        *,
        memory_recall: MemoryRecall | None = None,
        memory_top_k: int = 3,
    ) -> None:
        self.gateway = gateway or LLMGateway(prompt_version=REVIEWER_PROMPT_VERSION)
        self.memory_recall = memory_recall
        self.memory_top_k = memory_top_k

    def review_gap_draft(
        self,
        *,
        summary: str,
        rationale: str,
        entity_a: str,
        entity_b: str,
        evidence_quotes: list[str],
        force_refresh: bool = False,
    ) -> ReviewResult:
        """Review a drafted gap summary against its evidence.

        Args:
            summary: The draft summary.
            rationale: The draft rationale.
            entity_a: First entity name.
            entity_b: Second entity name.
            evidence_quotes: The supporting quotes the draft must be grounded in.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`ReviewResult` with the verdict and reasoning.
        """
        quotes = "\n".join(f"- {quote}" for quote in evidence_quotes)
        user = (
            f"Entity A: {entity_a}\n"
            f"Entity B: {entity_b}\n"
            f"Draft summary: {summary}\n"
            f"Draft rationale: {rationale}\n\n"
            f"Evidence excerpts:\n{quotes}"
        )
        user = self._with_memory(f"{entity_a} {entity_b} {summary}", user)
        return self._review(
            kind="agent-reviewer-gap", user=user, force_refresh=force_refresh
        )

    def review_feasibility_draft(
        self,
        *,
        justification: str,
        scores: dict[str, float],
        matched_datasets: list[dict],
        matched_benchmarks: list[dict],
        matched_frameworks: list[dict],
        force_refresh: bool = False,
    ) -> ReviewResult:
        """Review a drafted feasibility justification against its context.

        Args:
            justification: The draft justification.
            scores: Per-dimension and overall feasibility scores.
            matched_datasets: Datasets cited as context.
            matched_benchmarks: Benchmarks cited as context.
            matched_frameworks: Frameworks cited as context.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`ReviewResult` with the verdict and reasoning.
        """
        user = (
            f"Draft justification: {justification}\n"
            f"Scores: {scores}\n"
            f"Matched datasets: {matched_datasets}\n"
            f"Matched benchmarks: {matched_benchmarks}\n"
            f"Matched frameworks: {matched_frameworks}"
        )
        return self._review(
            kind="agent-reviewer-feasibility",
            user=user,
            force_refresh=force_refresh,
        )

    def _with_memory(self, query: str, user: str) -> str:
        """Prepend prior review notes when a memory recall hook is set.

        Args:
            query: The recall query.
            user: The base user prompt.

        Returns:
            The user prompt, optionally prefixed with recalled review notes.
        """
        if self.memory_recall is None:
            return user
        examples = self.memory_recall(query)[: self.memory_top_k]
        if not examples:
            return user
        block = "\n".join(f"- {ex}" for ex in examples)
        return (
            f"Prior review notes on similar drafts (reference only):\n{block}\n\n{user}"
        )

    def _review(
        self, *, kind: str, user: str, force_refresh: bool = False
    ) -> ReviewResult:
        """Run the reviewer prompt and normalize the verdict.

        Args:
            kind: The cache tag for this review family.
            user: The user prompt.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`ReviewResult` with a validated, normalized verdict.
        """
        parsed, cached = self.gateway.chat_json(
            kind=kind,
            system=REVIEWER_SYSTEM,
            user=user,
            schema=ReviewModel,
            max_tokens=env_max_tokens(AGENT_MAX_TOKENS_ENV),
            force_refresh=force_refresh,
        )
        suggested_edits = parsed.get("suggested_edits", {})
        if not isinstance(suggested_edits, dict):
            suggested_edits = {}
        return ReviewResult(
            action=str(parsed.get("action", "rewrite")),
            critique=str(parsed.get("critique", "")),
            suggested_edits=suggested_edits,
            reasoning=list(parsed.get("reasoning_steps", [])),
            raw=parsed,
            cached=cached,
        )
