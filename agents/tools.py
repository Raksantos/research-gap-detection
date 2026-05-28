from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool


class ToolRegistry:
    """Holds the tools an agent may use and renders them for LangGraph.

    Wraps plain Python callables as LangChain `StructuredTool`s so they can be
    passed to `create_react_agent`. Tool-call dispatch and error handling are
    LangGraph's `ToolNode` concern (it catches tool exceptions and feeds them
    back to the model), so this registry only stores and exposes the tools.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> BaseTool:
        self._tools[tool.name] = tool
        return tool

    def add_function(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        args_schema: Any | None = None,
    ) -> BaseTool:
        """Register a callable as a tool. Falls back to the function's name and
        docstring when `name`/`description` are omitted."""
        tool = StructuredTool.from_function(
            func,
            name=name,
            description=description,
            args_schema=args_schema,
        )
        return self.register(tool)

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def as_list(self) -> list[BaseTool]:
        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
