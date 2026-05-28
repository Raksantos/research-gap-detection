from __future__ import annotations

from typing import Any

from django.test import SimpleTestCase
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from agents.base import BaseAgent
from agents.tools import ToolRegistry


class FakeToolCallingModel(BaseChatModel):
    """Returns canned AIMessages in order (tool_calls preserved verbatim).

    `bind_tools` is a no-op returning self so `create_react_agent` can wire it
    up without a real tool-calling backend.
    """

    responses: list[AIMessage]
    _i: int = PrivateAttr(default=0)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.responses[self._i]
        self._i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"


class ToyAgent(BaseAgent):
    system_prompt = "You are a calculator."


class BaseAgentTests(SimpleTestCase):
    def test_runs_tool_then_returns_final_answer(self):
        calls: list[tuple[int, int]] = []

        def add(a: int, b: int) -> int:
            """Add two integers."""
            calls.append((a, b))
            return a + b

        tools = ToolRegistry()
        tools.add_function(add)
        model = FakeToolCallingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"}
                    ],
                ),
                AIMessage(content="The sum is 5."),
            ]
        )

        agent = ToyAgent(chat_model=model, tools=tools)
        result = agent.run("add 2 and 3")

        self.assertFalse(result.truncated)
        self.assertEqual(result.content, "The sum is 5.")
        self.assertEqual(calls, [(2, 3)])
        self.assertEqual(result.steps, 1)

    def test_returns_immediately_without_tool_calls(self):
        model = FakeToolCallingModel(responses=[AIMessage(content="Hello!")])
        agent = ToyAgent(chat_model=model, tools=ToolRegistry())
        result = agent.run("hi")
        self.assertFalse(result.truncated)
        self.assertEqual(result.content, "Hello!")
        self.assertEqual(result.steps, 0)
