#  Copyright © 2026 Bentley Systems, Incorporated
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import inspect
import unittest
from dataclasses import FrozenInstanceError

from parameterized import parameterized

from evo.common.mcp import McpToolMetadata, get_mcp_tool_metadata, mcp_tool


class TestMcpTool(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_function_and_method_behaviour(self) -> None:
        class Client:
            async def operation(self, value: int, *, offset: int = 1) -> int:
                """Read a value."""
                return value + offset

        original = Client.operation
        signature = inspect.signature(original)
        Client.operation = mcp_tool(effect="read")(original)

        self.assertIs(Client.operation, original)
        self.assertEqual(inspect.signature(Client.operation), signature)
        self.assertTrue(inspect.iscoroutinefunction(Client.operation))
        self.assertEqual(await Client().operation(3, offset=2), 5)
        self.assertEqual(inspect.getdoc(Client.operation), "Read a value.")
        self.assertEqual(get_mcp_tool_metadata(Client().operation), McpToolMetadata(effect="read"))

    @parameterized.expand(["read", "additive", "destructive"])
    def test_effect_and_description_metadata_are_immutable(self, effect: str) -> None:
        @mcp_tool(effect=effect, description="An explicit description.")
        async def operation() -> None:
            """Original SDK documentation."""

        metadata = get_mcp_tool_metadata(operation)
        self.assertEqual(metadata, McpToolMetadata(effect, "An explicit description."))
        self.assertEqual(inspect.getdoc(operation), "Original SDK documentation.")
        with self.assertRaises(FrozenInstanceError):
            metadata.effect = "destructive"

    @parameterized.expand([("unknown",), ("READ",), ("",), (None,), ([],)])
    def test_invalid_effect_is_rejected(self, effect: object) -> None:
        with self.assertRaisesRegex(ValueError, "effect must be"):
            mcp_tool(effect=effect)

    @parameterized.expand([("",), (" \n\t",)])
    def test_blank_description_is_rejected(self, description: str) -> None:
        with self.assertRaisesRegex(ValueError, "description must not be empty"):
            mcp_tool(effect="read", description=description)

    def test_non_string_description_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "description must be a string"):
            mcp_tool(effect="read", description=1)

    def test_effect_is_required(self) -> None:
        with self.assertRaises(TypeError):
            mcp_tool()

    @parameterized.expand([(None,), ("",), (" \n\t",)])
    def test_missing_effective_description_is_rejected(self, docstring: str | None) -> None:
        async def operation() -> None:
            pass

        operation.__doc__ = docstring
        with self.assertRaisesRegex(ValueError, "description or docstring"):
            mcp_tool(effect="read")(operation)
        self.assertIsNone(get_mcp_tool_metadata(operation))

    def test_explicit_description_does_not_require_a_docstring(self) -> None:
        async def operation() -> None:
            pass

        self.assertIs(mcp_tool(effect="read", description="Read a value.")(operation), operation)
        self.assertIsNone(operation.__doc__)

    def test_duplicate_decoration_is_rejected_without_replacing_metadata(self) -> None:
        @mcp_tool(effect="read")
        async def operation() -> None:
            """Read a value."""

        with self.assertRaisesRegex(ValueError, "already defined"):
            mcp_tool(effect="destructive")(operation)
        self.assertEqual(get_mcp_tool_metadata(operation), McpToolMetadata("read"))

    def test_undecorated_object_has_no_metadata(self) -> None:
        self.assertIsNone(get_mcp_tool_metadata(object()))

    def test_malformed_metadata_is_not_silently_ignored(self) -> None:
        async def operation() -> None:
            pass

        operation.__evo_mcp_tool__ = {"effect": "read"}
        with self.assertRaisesRegex(TypeError, "Invalid MCP tool metadata"):
            get_mcp_tool_metadata(operation)
