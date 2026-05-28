from __future__ import annotations

from django.test import SimpleTestCase
from langchain_core.tools import BaseTool

from agents.tools import ToolRegistry


def _add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class ToolRegistryTests(SimpleTestCase):
    def test_add_function_wraps_callable_as_tool(self):
        reg = ToolRegistry()
        tool = reg.add_function(_add)
        self.assertIsInstance(tool, BaseTool)
        self.assertEqual(tool.name, "_add")
        self.assertIn("integers", tool.description)
        self.assertEqual(reg.names(), ["_add"])
        self.assertEqual(len(reg), 1)
        self.assertIs(reg.get("_add"), tool)
        self.assertEqual([t.name for t in reg.as_list()], ["_add"])

    def test_tool_invokes_underlying_callable(self):
        reg = ToolRegistry()
        reg.add_function(_add)
        self.assertEqual(reg.get("_add").invoke({"a": 2, "b": 3}), 5)

    def test_custom_name_and_description(self):
        reg = ToolRegistry()
        reg.add_function(_add, name="sum_two", description="sums two numbers")
        self.assertEqual(reg.names(), ["sum_two"])
        self.assertEqual(reg.get("sum_two").description, "sums two numbers")
