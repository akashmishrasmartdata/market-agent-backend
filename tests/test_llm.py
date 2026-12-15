"""The LLM adapters turn provider failures into LlmError with a plain reason (no live API calls)."""

from __future__ import annotations

import asyncio

import anthropic
import pytest

from app.llm.anthropic_llm import AnthropicLLM
from app.llm.base import LlmError, ToolResult, ToolSpec


def test_no_credentials_is_a_clear_llm_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent-home-for-test")
    llm = AnthropicLLM(client=anthropic.AsyncAnthropic(api_key=None, max_retries=0))
    with pytest.raises(LlmError, match="no Anthropic credentials"):
        asyncio.run(llm.step("system", [{"role": "user", "content": "hi"}], [ToolSpec("market__quote", "q", {"type": "object", "properties": {}})]))


def test_tool_results_go_back_in_one_message_with_the_note():
    llm = AnthropicLLM(client=anthropic.AsyncAnthropic(api_key="x"))
    msg = llm.tool_results_message([ToolResult("a", "ok"), ToolResult("b", "ERROR: x", is_error=True)], "no steps left")
    assert msg["role"] == "user"
    assert msg["content"][0] == {"type": "tool_result", "tool_use_id": "a", "content": "ok"}
    assert msg["content"][1]["is_error"] is True and msg["content"][2] == {"type": "text", "text": "no steps left"}
