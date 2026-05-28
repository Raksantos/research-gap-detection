from __future__ import annotations

from typing import Any, Callable, NamedTuple

from agents.llm import LLMGateway


WRITER_PROMPT_VERSION = "agent-writer-v1"

# Optional few-shot hook. Sprint 2 ships without it; AgentMemory recall is
# wired in Sprint 4 by passing a callable that returns similar prior drafts.
MemoryRecall = Callable[[str], list[str]]


_GAP_SUMMARY_SYSTEM = """You are a research-gap explainer. Given two entities and a few abstract excerpts that hint at a gap between them, output JSON:
{
  "summary": "<one-sentence statement of the gap>",
  "rationale": "<2-3 sentences explaining why this is a gap and what evidence supports it>"
}
Be concrete: name the entities and the kind of gap. Ground every claim in the provided excerpts; do not invent facts, datasets, or citations."""


_FEASIBILITY_JUSTIFICATION_SYSTEM = """You assess how feasible it is to act on a research gap. Using only the scores and matched resources provided, write a justification of at most 120 words.
Do not invent datasets, benchmarks, or frameworks beyond those listed.
Output JSON: {"justification": "<single paragraph>"}"""


class GapDraft(NamedTuple):
    summary: str
    rationale: str
    raw: dict[str, Any]
    cached: bool


class FeasibilityDraft(NamedTuple):
    justification: str
    raw: dict[str, Any]
    cached: bool


class WriterAgent:
    """Generates gap summaries/rationales and feasibility justifications.

    Two prompts, one class: ``draft_gap_summary`` (Etapa 3) and
    ``draft_feasibility_justification`` (Etapa 4) are intentionally separate
    methods with distinct cache ``kind``s so a prompt edit to one never
    invalidates the other's cached responses.

    Memory-backed few-shot is optional: pass ``memory_recall`` to inject
    similar prior drafts into the prompt. The recall lands in Sprint 4; the
    hook keeps agent code stable until then.
    """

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
        quotes_block = "\n".join(f"- {q}" for q in evidence_quotes)
        user = (
            f"Entity A: {entity_a}\n"
            f"Entity B: {entity_b}\n\n"
            f"Evidence excerpts from abstracts:\n{quotes_block}"
        )
        user = self._with_memory(f"{entity_a} {entity_b}", user)
        parsed, cached = self.gateway.chat_json(
            kind="agent-writer-gap",
            system=_GAP_SUMMARY_SYSTEM,
            user=user,
            force_refresh=force_refresh,
        )
        return GapDraft(
            summary=str(parsed.get("summary", "")),
            rationale=str(parsed.get("rationale", "")),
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
            system=_FEASIBILITY_JUSTIFICATION_SYSTEM,
            user=user,
            force_refresh=force_refresh,
        )
        return FeasibilityDraft(
            justification=str(parsed.get("justification", "")),
            raw=parsed,
            cached=cached,
        )

    def _with_memory(self, query: str, user: str) -> str:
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
