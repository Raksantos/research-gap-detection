"""Gap-detection LLM helpers: abstract classification and gap summarization.

These wrap the shared provider-agnostic gateway (:class:`agents.llm.LLMGateway`)
with the prompts, input sanitization, and parsing specific to gap detection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from agents.guardrails import sanitize_ingested_text

if TYPE_CHECKING:
    from agents.llm import LLMGateway


PROMPT_VERSION = "gaps-v1"


_CLASSIFY_SYSTEM = """You are a research-gap classifier. Given a paper abstract, output JSON:
{
  "has_implicit_gap": bool,
  "gap_phrases": [
    {"phrase_type": "future_work|limitation|underexplored|remains_unclear",
     "quote": "<exact span from abstract>",
     "confidence": 0..1}
  ],
  "candidate_gap_topics": ["<short noun phrase>", ...]
}
Only emit phrases actually present in the text. If no gap signal, return has_implicit_gap=false and empty arrays."""


_SUMMARIZE_SYSTEM = """You are a research-gap explainer. Given two entities and a few abstract excerpts that hint at a gap between them, output JSON:
{
  "summary": "<one-sentence statement of the gap>",
  "rationale": "<2-3 sentences explaining why this is a gap and what evidence supports it>"
}
Be concrete: name the entities and the kind of gap. Do not invent facts."""


class ClassificationResult(NamedTuple):
    """Structured result of classifying an abstract for implicit gaps."""

    has_implicit_gap: bool
    gap_phrases: list[dict[str, Any]]
    candidate_gap_topics: list[str]
    raw: dict[str, Any]
    cached: bool


class GapSummary(NamedTuple):
    """Structured gap summary and rationale produced from evidence quotes."""

    summary: str
    rationale: str
    raw: dict[str, Any]
    cached: bool


def classify_abstract(
    gateway: LLMGateway,
    title: str,
    abstract: str,
    *,
    force_refresh: bool = False,
) -> ClassificationResult:
    """Classify an abstract for implicit research-gap signals.

    Args:
        gateway: The shared LLM gateway.
        title: The paper title.
        abstract: The paper abstract.
        force_refresh: When ``True``, bypass the cache and re-query.

    Returns:
        A :class:`ClassificationResult` with gap flags, phrases, and topics.

    Raises:
        ValueError: If the model returns content that is not valid JSON.
    """
    user = (
        f"Title: {sanitize_ingested_text(title)}\n\n"
        f"Abstract:\n{sanitize_ingested_text(abstract)}"
    )
    parsed, cached = gateway.chat_json(
        kind="classify",
        system=_CLASSIFY_SYSTEM,
        user=user,
        force_refresh=force_refresh,
    )
    return ClassificationResult(
        has_implicit_gap=bool(parsed.get("has_implicit_gap", False)),
        gap_phrases=parsed.get("gap_phrases", []),
        candidate_gap_topics=parsed.get("candidate_gap_topics", []),
        raw=parsed,
        cached=cached,
    )


def summarize_gap(
    gateway: LLMGateway,
    entity_a_name: str,
    entity_b_name: str,
    evidence_quotes: list[str],
    *,
    force_refresh: bool = False,
) -> GapSummary:
    """Summarize a gap between two entities from evidence quotes.

    Args:
        gateway: The shared LLM gateway.
        entity_a_name: First entity name.
        entity_b_name: Second entity name.
        evidence_quotes: Supporting quotes drawn from abstracts (sanitized here).
        force_refresh: When ``True``, bypass the cache and re-query.

    Returns:
        A :class:`GapSummary` with a one-sentence summary and rationale.

    Raises:
        ValueError: If the model returns content that is not valid JSON.
    """
    quotes_block = "\n".join(f"- {sanitize_ingested_text(q)}" for q in evidence_quotes)
    user = (
        f"Entity A: {entity_a_name}\n"
        f"Entity B: {entity_b_name}\n\n"
        f"Evidence excerpts from abstracts:\n{quotes_block}"
    )
    parsed, cached = gateway.chat_json(
        kind="summarize",
        system=_SUMMARIZE_SYSTEM,
        user=user,
        force_refresh=force_refresh,
    )
    return GapSummary(
        summary=str(parsed.get("summary", "")),
        rationale=str(parsed.get("rationale", "")),
        raw=parsed,
        cached=cached,
    )
