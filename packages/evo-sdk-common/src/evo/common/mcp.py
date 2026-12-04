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

"""SDK-owned metadata for operations exposed through MCP."""

from collections.abc import Callable
from dataclasses import dataclass
from inspect import getdoc
from typing import Literal, TypeVar

__all__ = ["McpToolEffect", "McpToolMetadata", "get_mcp_tool_metadata", "mcp_tool"]

McpToolEffect = Literal["read", "additive", "destructive"]
_Function = TypeVar("_Function", bound=Callable)
_METADATA_ATTRIBUTE = "__evo_mcp_tool__"


@dataclass(frozen=True)
class McpToolMetadata:
    """Describe an operation's effects and optionally provide agent-facing text.

    ``read`` does not change service data. ``additive`` adds data without replacing
    or removing existing information. ``destructive`` may change or remove existing data.
    These classifications do not grant permission or guarantee idempotency.
    """

    effect: McpToolEffect
    description: str | None = None

    def __post_init__(self) -> None:
        if self.effect not in ("read", "additive", "destructive"):
            raise ValueError("MCP tool effect must be 'read', 'additive', or 'destructive'")
        if self.description is not None:
            if not isinstance(self.description, str):
                raise TypeError("MCP tool description must be a string or None")
            if not self.description.strip():
                raise ValueError("MCP tool description must not be empty")


def mcp_tool(*, effect: McpToolEffect, description: str | None = None) -> Callable[[_Function], _Function]:
    """Opt an SDK operation into MCP discovery without changing the function.

    Consumers use the operation's docstring when ``description`` is omitted.
    Apply this decorator once to an async instance method on a public client.
    """
    metadata = McpToolMetadata(effect=effect, description=description)

    def decorate(function: _Function) -> _Function:
        if hasattr(function, _METADATA_ATTRIBUTE):
            raise ValueError("MCP tool metadata is already defined on this function")
        if not (description or getdoc(function) or "").strip():
            raise ValueError("MCP tool requires a non-empty description or docstring")
        setattr(function, _METADATA_ATTRIBUTE, metadata)
        return function

    return decorate


def get_mcp_tool_metadata(obj: object) -> McpToolMetadata | None:
    """Return an operation's metadata, or None when it has not opted in."""
    metadata = getattr(obj, _METADATA_ATTRIBUTE, None)
    if metadata is not None and not isinstance(metadata, McpToolMetadata):
        raise TypeError("Invalid MCP tool metadata")
    return metadata
