"""Shared data structures for agent-driven control."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolCall:
    """A requested tool invocation emitted by a model backend."""

    call_id: str
    name: str
    arguments: dict[str, Any]

    def as_openai_dict(self) -> dict[str, Any]:
        import json

        return {
            "id": self.call_id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass(frozen=True)
class ToolDefinition:
    """Tool metadata plus the Python callable that fulfills it."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    requires_confirmation: bool = False

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ChatReply:
    """A rendered reply returned to the CLI or GUI."""

    text: str
    pending_approval: bool = False
    pending_actions: tuple[str, ...] = field(default_factory=tuple)
    tool_notes: tuple[str, ...] = field(default_factory=tuple)
