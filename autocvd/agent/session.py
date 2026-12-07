"""Chat session orchestration for AutoCVD."""

from __future__ import annotations

import json
from typing import Any

from autocvd.core.api import AutoCVDSystem
from .models import ChatReply, ToolCall
from .openai_backend import OpenAIChatBackend
from .tooling import build_tool_definitions, execute_tool


DEFAULT_SYSTEM_PROMPT = """You are AutoCVD, an experimental operations assistant for a CVD furnace, microscope, camera, and microscope stage.

You are careful, concise, and honest about hardware actions.
Use tools whenever you need real instrument state or need to take action.
Never claim that hardware changed unless a tool was actually executed.
If the user asks for an experiment, think through the sequence, watch for ambiguity, and explain the plan briefly before acting.
High-risk hardware actions require an explicit approval step that is enforced by the application, so tell the user what will happen when approval is needed.
"""


class ChatAgentSession:
    """Stateful tool-calling session shared by the CLI and GUI."""

    def __init__(
        self,
        *,
        backend: OpenAIChatBackend,
        system: AutoCVDSystem | None = None,
        auto_approve: bool = False,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.backend = backend
        self.system = system or AutoCVDSystem()
        self.auto_approve = bool(auto_approve)
        self.system_prompt = str(system_prompt).strip()
        self._tools = build_tool_definitions(self.system)
        self._tool_schemas = [tool.as_openai_tool() for tool in self._tools.values()]
        self._messages = self._fresh_messages()
        self._pending_tool_calls: list[ToolCall] = []
        self._pending_assistant_message_index: int | None = None

    def _fresh_messages(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self.system_prompt}]

    def clear(self) -> ChatReply:
        self._messages = self._fresh_messages()
        self._pending_tool_calls = []
        self._pending_assistant_message_index = None
        return ChatReply("Started a fresh AutoCVD chat session.")

    def cancel_pending(self) -> ChatReply:
        if not self._pending_tool_calls:
            return ChatReply("There is no pending hardware action to cancel.")
        self._pending_tool_calls = []
        if self._pending_assistant_message_index is not None:
            del self._messages[self._pending_assistant_message_index :]
            self._pending_assistant_message_index = None
        return ChatReply("Cancelled the pending hardware action.")

    def send(self, user_text: str | None = None, *, approve: bool = False) -> ChatReply:
        if approve:
            return self._approve_pending()

        text = (user_text or "").strip()
        if not text:
            return ChatReply("Type a message, or approve a pending action.")

        if self._pending_tool_calls:
            return ChatReply(
                "There is a pending hardware action waiting for approval. Approve it or cancel it before sending a new request.",
                pending_approval=True,
                pending_actions=tuple(self._describe_tool_call(call) for call in self._pending_tool_calls),
            )

        self._messages.append({"role": "user", "content": text})
        return self._model_step()

    def _approve_pending(self) -> ChatReply:
        if not self._pending_tool_calls:
            return ChatReply("There is nothing waiting for approval.")
        return self._execute_pending_tool_calls()

    def _model_step(self) -> ChatReply:
        assistant_message, tool_calls = self.backend.complete(self._messages, self._tool_schemas)
        self._messages.append(assistant_message)
        if not tool_calls:
            text = (assistant_message.get("content") or "").strip() or "Done."
            return ChatReply(text)

        if self.auto_approve or not any(self._requires_confirmation(call) for call in tool_calls):
            return self._execute_tool_calls(tool_calls)

        self._pending_tool_calls = list(tool_calls)
        self._pending_assistant_message_index = len(self._messages) - 1
        content = (assistant_message.get("content") or "").strip()
        if not content:
            content = "I can do that. Please approve the hardware action before I execute it."
        return ChatReply(
            content,
            pending_approval=True,
            pending_actions=tuple(self._describe_tool_call(call) for call in tool_calls),
        )

    def _execute_pending_tool_calls(self) -> ChatReply:
        tool_calls = list(self._pending_tool_calls)
        self._pending_tool_calls = []
        self._pending_assistant_message_index = None
        return self._execute_tool_calls(tool_calls)

    def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> ChatReply:
        notes: list[str] = []
        for call in tool_calls:
            tool = self._tools.get(call.name)
            if tool is None:
                raise RuntimeError(f"Model requested unknown tool: {call.name}")
            result = execute_tool(tool, call.arguments)
            rendered = json.dumps(result, indent=2, default=str)
            notes.append(f"{call.name}({call.arguments})")
            self._messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "name": call.name,
                    "content": rendered,
                }
            )

        for _ in range(8):
            assistant_message, next_calls = self.backend.complete(self._messages, self._tool_schemas)
            self._messages.append(assistant_message)
            if not next_calls:
                text = (assistant_message.get("content") or "").strip() or "Done."
                return ChatReply(text, tool_notes=tuple(notes))
            if self.auto_approve or not any(self._requires_confirmation(call) for call in next_calls):
                for call in next_calls:
                    tool = self._tools.get(call.name)
                    if tool is None:
                        raise RuntimeError(f"Model requested unknown tool: {call.name}")
                    result = execute_tool(tool, call.arguments)
                    rendered = json.dumps(result, indent=2, default=str)
                    notes.append(f"{call.name}({call.arguments})")
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "name": call.name,
                            "content": rendered,
                        }
                    )
                continue

            self._pending_tool_calls = list(next_calls)
            self._pending_assistant_message_index = len(self._messages) - 1
            content = (assistant_message.get("content") or "").strip()
            if not content:
                content = "I need approval before continuing with the next hardware action."
            return ChatReply(
                content,
                pending_approval=True,
                pending_actions=tuple(self._describe_tool_call(call) for call in next_calls),
                tool_notes=tuple(notes),
            )

        raise RuntimeError("The agent exceeded the maximum tool-calling loop depth.")

    def _describe_tool_call(self, call: ToolCall) -> str:
        if call.arguments:
            return f"{call.name} {json.dumps(call.arguments, sort_keys=True)}"
        return call.name

    def _requires_confirmation(self, call: ToolCall) -> bool:
        tool = self._tools.get(call.name)
        if tool is None:
            raise RuntimeError(f"Model requested unknown tool: {call.name}")
        return tool.requires_confirmation


def create_default_session(
    *,
    model: str | None = None,
    auto_approve: bool = False,
    system: AutoCVDSystem | None = None,
) -> ChatAgentSession:
    backend = OpenAIChatBackend(model=model)
    return ChatAgentSession(backend=backend, system=system, auto_approve=auto_approve)
