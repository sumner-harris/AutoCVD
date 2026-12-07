"""OpenAI-backed chat model adapter for AutoCVD."""

from __future__ import annotations

import json
import os
from typing import Any

from .models import ToolCall


DEFAULT_OPENAI_MODEL = os.environ.get("AUTOCVD_AGENT_MODEL", "gpt-5.4")


class OpenAIChatBackend:
    """Thin wrapper over the OpenAI Chat Completions API with tool calling."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI SDK is not installed. Install the package dependencies with `uv sync`."
            ) from exc

        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it in the environment before launching AutoCVD chat."
            )

        self.model = model or DEFAULT_OPENAI_MODEL
        self.temperature = float(temperature)
        self.client = OpenAI(api_key=resolved_api_key, base_url=base_url)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[dict[str, Any], list[ToolCall]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=self.temperature,
        )
        message = response.choices[0].message
        content = message.content or ""

        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            arguments = call.function.arguments
            try:
                parsed = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Model returned invalid JSON arguments for tool {call.function.name!r}: {arguments}") from exc
            tool_calls.append(
                ToolCall(
                    call_id=call.id,
                    name=call.function.name,
                    arguments=parsed,
                )
            )

        assistant_message = {
            "role": "assistant",
            "content": content,
        }
        if tool_calls:
            assistant_message["tool_calls"] = [call.as_openai_dict() for call in tool_calls]
        return assistant_message, tool_calls
