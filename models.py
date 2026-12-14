from dataclasses import dataclass, fields
from typing import Any, TypedDict

from typing_extensions import NotRequired


# {"role": "user", "content": "What is in the Blender scene?"}
ChatMessage = dict[str, Any]


# /api/chat request after a tool call
# {"model": "qwen3:8b", "stream": false,
#  "messages": [{"role": "user", "content": "What is in the Blender scene?"},
#               {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_scene_info", "arguments": {}}}]},
#               {"role": "tool", "tool_name": "get_scene_info", "content": "One cube"}],
#  "tools": [{"type": "function", "function": {"name": "get_scene_info", "description": "List scene objects",
#                                              "parameters": {"type": "object", "properties": {}}}}]}
@dataclass
class _ChatPayload:
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    options: dict[str, int | float] | None = None
    keep_alive: int | str | None = None
    think: bool | str | None = None
    tools: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        return {name: value for name, value in payload.items() if value is not None}


# {"name": "get_scene_info", "arguments": {}}
class _ToolFunction(TypedDict):
    name: str
    arguments: NotRequired[object]


# {"function": {"name": "get_scene_info", "arguments": {}}}
class _ToolCall(TypedDict):
    id: NotRequired[str]
    function: _ToolFunction


# Parsed chat response with a tool call
# {"content": "", "thinking": "", "truncated": false, "timing": "total 1.20s",
#  "tool_calls": [{"function": {"name": "get_scene_info", "arguments": {}}}],
#  "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_scene_info", "arguments": {}}}]}}
@dataclass(frozen=True)
class _ChatResponse:
    content: str
    thinking: object
    tool_calls: list[_ToolCall]
    truncated: bool
    timing: str
    message: ChatMessage


# One saved JSONL record, wrapped here for readability
# {"session": "demo",
#  "messages": [{"role": "user", "content": "What is in the Blender scene?"},
#               {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_scene_info", "arguments": {}}}]},
#               {"role": "tool", "tool_name": "get_scene_info", "content": "One cube"},
#               {"role": "assistant", "content": "The scene contains one cube."}]}
class HistoryTurn(TypedDict):
    session: str
    messages: list[ChatMessage]
    include_in_context: NotRequired[bool]
