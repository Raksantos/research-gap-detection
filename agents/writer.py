"""Writer agent: drafts gap summaries and feasibility justifications.

Both methods use a Chain-of-Thought prompt (an ordered ``reasoning_steps`` array
precedes the answer) and validate the model output against a Pydantic schema.
The two prompts use distinct cache ``kind`` tags so a prompt edit to one never
invalidates the other's cached responses. An optional ``memory_recall`` hook can
inject similar prior drafts as few-shot style references.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

from agents.guardrails import env_max_tokens, sanitize_ingested_text
from agents.llm import LLMGateway
from agents.prompts import (
    WRITER_FEASIBILITY_JUSTIFICATION_SYSTEM,
    WRITER_GAP_SUMMARY_SYSTEM,
)
from agents.schemas import FeasibilityJustificationModel, GapDraftModel


WRITER_PROMPT_VERSION = "agent-writer-v1"
AGENT_MAX_TOKENS_ENV = "AGENT_LLM_MAX_TOKENS"

MemoryRecall = Callable[[str], list[str]]


class GapDraft(NamedTuple):
    """A drafted gap summary and rationale with its reasoning trace."""

    summary: str
    rationale: str
    reasoning: list[str]
    raw: dict[str, Any]
    cached: bool


class FeasibilityDraft(NamedTuple):
    """A drafted feasibility justification with its reasoning trace."""

    justification: str
    reasoning: list[str]
    raw: dict[str, Any]
    cached: bool


class WriterAgent:
    """Generates gap summaries/rationales and feasibility justifications."""

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        *,
        memory_recall: MemoryRecall | None = None,
        memory_top_k: int = 3,
    ) -> None:
        self.gateway = gateway or LLMGateway(prompt_version=WRITER_PROMPT_VERSION)
        self.memory_recall = memory_recall
        self.memory_top_k = memory_top_k

    def draft_gap_summary(
        self,
        *,
        entity_a: str,
        entity_b: str,
        evidence_quotes: list[str],
        force_refresh: bool = False,
    ) -> GapDraft:
        """Draft a one-sentence gap summary and rationale from evidence.

        Args:
            entity_a: First entity name.
            entity_b: Second entity name.
            evidence_quotes: Supporting quotes; sanitized before use.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`GapDraft` with the summary, rationale, and CoT reasoning.

        Raises:
            ValueError: If the model returns content that is not valid JSON.
            agents.guardrails.GuardrailError: If validation fails in strict mode.
        """
        quotes_block = "\n".join(
            f"- {sanitize_ingested_text(q)}" for q in evidence_quotes
        )
        user = (
            f"Entity A: {entity_a}\n"
            f"Entity B: {entity_b}\n\n"
            f"Evidence excerpts from abstracts:\n{quotes_block}"
        )
        user = self._with_memory(f"{entity_a} {entity_b}", user)
        parsed, cached = self.gateway.chat_json(
            kind="agent-writer-gap",
            system=WRITER_GAP_SUMMARY_SYSTEM,
            user=user,
            schema=GapDraftModel,
            max_tokens=env_max_tokens(AGENT_MAX_TOKENS_ENV),
            force_refresh=force_refresh,
        )
        return GapDraft(
            summary=str(parsed.get("summary", "")),
            rationale=str(parsed.get("rationale", "")),
            reasoning=list(parsed.get("reasoning_steps", [])),
            raw=parsed,
            cached=cached,
        )

    def draft_feasibility_justification(
        self,
        *,
        gap_summary: str,
        gap_rationale: str,
        terms: list[str],
        scores: dict[str, float],
        cost_tier: str,
        complexity_tier: str,
        matched_datasets: list[dict],
        matched_benchmarks: list[dict],
        matched_frameworks: list[dict],
        force_refresh: bool = False,
    ) -> FeasibilityDraft:
        """Draft a feasibility justification grounded in scores and resources.

        Args:
            gap_summary: The gap summary under assessment.
            gap_rationale: The gap rationale.
            terms: The gap's salient terms.
            scores: Per-dimension and overall feasibility scores.
            cost_tier: Estimated cost tier.
            complexity_tier: Estimated complexity tier.
            matched_datasets: Datasets matched during research.
            matched_benchmarks: Benchmarks matched during research.
            matched_frameworks: Frameworks matched during research.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`FeasibilityDraft` with the justification and reasoning.

        Raises:
            ValueError: If the model returns content that is not valid JSON.
            agents.guardrails.GuardrailError: If validation fails in strict mode.
        """
        user = (
            f"Gap summary: {gap_summary}\n"
            f"Gap rationale: {gap_rationale}\n"
            f"Terms: {', '.join(terms)}\n"
            f"Scores: {scores}\n"
            f"Cost tier: {cost_tier}\n"
            f"Complexity tier: {complexity_tier}\n"
            f"Matched datasets: {matched_datasets}\n"
            f"Matched benchmarks: {matched_benchmarks}\n"
            f"Matched frameworks: {matched_frameworks}"
        )
        parsed, cached = self.gateway.chat_json(
            kind="agent-writer-feasibility",
            system=WRITER_FEASIBILITY_JUSTIFICATION_SYSTEM,
            user=user,
            schema=FeasibilityJustificationModel,
            max_tokens=env_max_tokens(AGENT_MAX_TOKENS_ENV),
            force_refresh=force_refresh,
        )
        return FeasibilityDraft(
            justification=str(parsed.get("justification", "")),
            reasoning=list(parsed.get("reasoning_steps", [])),
            raw=parsed,
            cached=cached,
        )

    def _with_memory(self, query: str, user: str) -> str:
        """Prepend few-shot style references when a memory recall hook is set.

        Args:
            query: The recall query.
            user: The base user prompt.

        Returns:
            The user prompt, optionally prefixed with recalled examples.
        """
        if self.memory_recall is None:
            return user
        examples = self.memory_recall(query)[: self.memory_top_k]
        if not examples:
            return user
        block = "\n".join(f"- {ex}" for ex in examples)
        return (
            "Similar gap summaries written previously "
            "(style reference only, do not copy their facts):\n"
            f"{block}\n\n{user}"
        )
