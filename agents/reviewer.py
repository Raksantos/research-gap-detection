from __future__ import annotations

from typing import Any, Callable, NamedTuple

from agents.llm import LLMGateway


REVIEWER_PROMPT_VERSION = "agent-reviewer-v1"

MemoryRecall = Callable[[str], list[str]]

_SYSTEM = """You review research-gap drafts for factual grounding and usefulness.
Given a draft and its source context, return JSON:
{
  "action": "approve|rewrite",
  "critique": "<short critique>",
  "suggested_edits": {"summary": "...", "rationale": "...", "justification": "..."}
}
Approve only when the draft is concrete, grounded in the supplied context, and does not invent unsupported facts. Use rewrite when it is vague, unsupported, or misses important context."""


class ReviewResult(NamedTuple):
    action: str
    critique: str
    suggested_edits: dict[str, Any]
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

    def _with_memory(self, query: str, user: str) -> str:
        if self.memory_recall is None:
            return user
        examples = self.memory_recall(query)[: self.memory_top_k]
        if not examples:
            return user
        block = "\n".join(f"- {ex}" for ex in examples)
        return (
            "Prior review notes on similar drafts (reference only):\n"
            f"{block}\n\n{user}"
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

    def _review(
        self, *, kind: str, user: str, force_refresh: bool = False
    ) -> ReviewResult:
        parsed, cached = self.gateway.chat_json(
            kind=kind,
            system=_SYSTEM,
            user=user,
            force_refresh=force_refresh,
        )
        action = str(parsed.get("action", "rewrite")).lower()
        if action not in {"approve", "rewrite"}:
            action = "rewrite"
        suggested_edits = parsed.get("suggested_edits", {})
        if not isinstance(suggested_edits, dict):
            suggested_edits = {}
        return ReviewResult(
            action=action,
            critique=str(parsed.get("critique", "")),
            suggested_edits=suggested_edits,
            raw=parsed,
            cached=cached,
        )
