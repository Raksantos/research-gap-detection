from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent

from agents.llm import LLMGateway
from agents.tools import ToolRegistry


# A ReAct turn is model -> tool -> model, so the recursion limit must allow
# roughly 2 graph steps per tool call plus the final answer.
DEFAULT_RECURSION_LIMIT = 12


@dataclass
class AgentResult:
    content: str | None
    messages: list[Any]
    truncated: bool
    steps: int  # number of tool calls executed


class BaseAgent:
    """Base for tool-using agents: a system prompt + a tool set wrapped in a
    LangGraph ReAct agent.

    Subclasses set `system_prompt`/`memory_scope` and populate `tools`. JSON-only
    agents (Writer/Reviewer) don't need this — they call `LLMGateway.chat_json`
    directly. Pure-Python agents (Prioritizer) don't need an LLM at all.
    """

    system_prompt: str = ""
    memory_scope: str = ""

    def __init__(
        self,
        *,
        chat_model: Any | None = None,
        gateway: LLMGateway | None = None,
        tools: ToolRegistry | None = None,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    ) -> None:
        self.gateway = gateway or LLMGateway()
        # Injectable so tests pass a fake chat model and never build ChatLiteLLM.
        self.chat_model = chat_model or self.gateway.build_agent_chat_model()
        self.tools = tools or ToolRegistry()
        self.recursion_limit = recursion_limit
        self._graph = create_react_agent(
            self.chat_model,
            self.tools.as_list(),
            prompt=self.system_prompt or None,
        )

    def run(self, user: str) -> AgentResult:
        inputs = {"messages": [{"role": "user", "content": user}]}
        config = {"recursion_limit": self.recursion_limit}
        try:
            state = self._graph.invoke(inputs, config=config)
        except GraphRecursionError:
            # Exhausting the step budget is not exceptional — let callers decide.
            return AgentResult(
                content=None, messages=[], truncated=True, steps=self.recursion_limit
            )
        messages = state["messages"]
        final = messages[-1]
        steps = sum(1 for m in messages if getattr(m, "type", None) == "tool")
        return AgentResult(
            content=getattr(final, "content", None),
            messages=messages,
            truncated=False,
            steps=steps,
        )
