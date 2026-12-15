"""
The agent's LLM, provider-neutral. A turn's loop talks to it through `step()`; each provider keeps its own message
format (the runtime only appends what the provider hands back, so a conversation is append-only within a turn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Protocol


@dataclass
class ToolSpec:
    name: str  # provider-safe name, e.g. "market__quote" (skill id "market.quote")
    description: str
    input_schema: dict


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    error: Optional[str] = None  # the arguments could not be read (bad JSON): answered as an error result


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class LlmStep:
    text: str
    calls: List[ToolCall]
    usage: Usage
    model: str
    stop_reason: str
    assistant_message: Any  # appended to the conversation as-is
    refused: bool = False


@dataclass
class ToolResult:
    call_id: str
    text: str
    is_error: bool = False


@dataclass
class JsonResult:
    data: dict
    usage: Usage
    model: str


class LlmError(Exception):
    """The LLM could not be reached or refused the request (rate limit, key, network)."""


class LLM(Protocol):
    provider: str
    model: str

    def user_message(self, text: str) -> Any: ...

    def tool_results_message(self, results: List[ToolResult], note: Optional[str] = None) -> Any: ...

    async def step(self, system: str, messages: List[Any], tools: List[ToolSpec]) -> LlmStep: ...

    async def complete_json(self, system: str, prompt: str, schema: dict, max_tokens: int = 16000) -> JsonResult: ...


@dataclass
class Conversation:
    """One turn's messages in the provider's format."""

    messages: List[Any] = field(default_factory=list)
