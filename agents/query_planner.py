"""Query-planner agent: turns a free-text theme into a literature-search plan.

This agent powers the theme-only autonomy flow: the user supplies only a research
theme and the planner derives a concrete search query, the relevant sources, and
an optional year window using a Chain-of-Thought prompt validated against
:class:`~agents.schemas.QueryPlanModel`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from agents.guardrails import env_max_tokens, sanitize_ingested_text
from agents.llm import LLMGateway
from agents.prompts import QUERY_PLANNER_SYSTEM
from agents.schemas import QueryPlanModel


QUERY_PLANNER_PROMPT_VERSION = "agent-query-planner-v1"
AGENT_MAX_TOKENS_ENV = "AGENT_LLM_MAX_TOKENS"

VALID_SOURCES = ("arxiv", "openalex", "semantic_scholar", "acl_anthology")


class QueryPlan(NamedTuple):
    """A planned literature search derived from a theme."""

    query: str
    sources: list[str]
    year_min: int | None
    year_max: int | None
    reasoning: list[str]
    raw: dict[str, Any]
    cached: bool


class QueryPlannerAgent:
    """Plans a literature search from a research theme using Chain-of-Thought."""

    def __init__(self, gateway: LLMGateway | None = None) -> None:
        self.gateway = gateway or LLMGateway(
            prompt_version=QUERY_PLANNER_PROMPT_VERSION
        )

    def plan(self, theme: str, *, force_refresh: bool = False) -> QueryPlan:
        """Derive a search plan from a free-text theme.

        Args:
            theme: The user's research theme; sanitized before use.
            force_refresh: When ``True``, bypass the cache.

        Returns:
            A :class:`QueryPlan`. The query falls back to the sanitized theme
            when the model returns an empty query; sources are filtered to the
            known connectors.

        Raises:
            ValueError: If the model returns content that is not valid JSON.
            agents.guardrails.GuardrailError: If validation fails in strict mode.
        """
        clean_theme = sanitize_ingested_text(theme)
        parsed, cached = self.gateway.chat_json(
            kind="agent-query-planner",
            system=QUERY_PLANNER_SYSTEM,
            user=f"Theme: {clean_theme}",
            schema=QueryPlanModel,
            max_tokens=env_max_tokens(AGENT_MAX_TOKENS_ENV),
            force_refresh=force_refresh,
        )
        query = str(parsed.get("query") or "").strip() or clean_theme
        sources = [s for s in parsed.get("sources", []) if s in VALID_SOURCES]
        return QueryPlan(
            query=query,
            sources=sources,
            year_min=parsed.get("year_min"),
            year_max=parsed.get("year_max"),
            reasoning=list(parsed.get("reasoning_steps", [])),
            raw=parsed,
            cached=cached,
        )
