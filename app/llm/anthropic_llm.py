"""
Claude through the Anthropic SDK (default: Claude Opus 5.5). Native tool use: the skills are the tools, Claude may call
several at once, and every result goes back in one message.

- Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login` (the SDK finds either).
- Effort (LLM_EFFORT, default medium) sets how hard it thinks; thinking cannot be switched off on Opus 5.5.
- Refusal fallback is on: if a safety classifier declines, the API re-runs the request on Anthropic's recommended
  fallback model (`fallbacks: "default"`); a final refusal is answered politely.
- Prompt caching: the system prompt and tools are the same for every request of an agent, so they are cached.
- Within one turn the messages are append-only (the assistant content goes back exactly as received, thinking blocks
  included); earlier turns are replayed as plain text, with no thinking.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional

import anthropic

from .. import config
from .base import JsonResult, LlmError, LlmStep, ToolCall, ToolResult, ToolSpec, Usage

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _usage(u: Any) -> Usage:
    return Usage(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, model: str = "", effort: str = config.LLM_EFFORT, max_tokens: int = config.LLM_MAX_TOKENS, client: Optional[anthropic.AsyncAnthropic] = None) -> None:
        self.model = model or DEFAULT_MODEL
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client or anthropic.AsyncAnthropic(timeout=config.LLM_TIMEOUT_SECONDS)

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def tool_results_message(self, results: List[ToolResult], note: Optional[str] = None) -> dict:
        content: List[dict] = [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.text, **({"is_error": True} if r.is_error else {})} for r in results
        ]
        if note:
            # A reminder after the results (never edited later), e.g. "no tool calls left".
            content.append({"type": "text", "text": note})
        return {"role": "user", "content": content}

    async def _create(self, **kwargs) -> Any:
        try:
            return await self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                output_config={"effort": self.effort, **kwargs.pop("output_config", {})},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                cache_control={"type": "ephemeral"},
                **kwargs,
            )
        except anthropic.AuthenticationError as exc:
            raise LlmError("the Anthropic API key is missing or wrong (set ANTHROPIC_API_KEY or run `ant auth login`)") from exc
        except anthropic.RateLimitError as exc:
            raise LlmError("the Anthropic API is rate-limiting this key; try again in a minute") from exc
        except anthropic.BadRequestError as exc:
            raise LlmError(f"the Anthropic API refused the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LlmError(f"the Anthropic API answered {exc.status_code}; try again shortly") from exc
        except anthropic.APIConnectionError as exc:
            raise LlmError("the Anthropic API could not be reached (network)") from exc
        except TypeError as exc:
            # The SDK found no credentials at all (no ANTHROPIC_API_KEY, no `ant auth login` profile).
            if "authentication method" in str(exc):
                raise LlmError("no Anthropic credentials are set up on the server (set ANTHROPIC_API_KEY, or run `ant auth login`)") from exc
            raise

    async def step(self, system: str, messages: List[Any], tools: List[ToolSpec]) -> LlmStep:
        resp = await self._create(
            system=[{"type": "text", "text": system}],
            messages=messages,
            tools=[{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools],
        )
        if resp.stop_reason == "refusal":
            return LlmStep(
                text="I can't help with that request.", calls=[], usage=_usage(resp.usage), model=resp.model,
                stop_reason="refusal", assistant_message={"role": "assistant", "content": resp.content}, refused=True,
            )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        calls = []
        for b in resp.content:
            if getattr(b, "type", "") == "tool_use":
                args = b.input if isinstance(b.input, dict) else {}
                calls.append(ToolCall(id=b.id, name=b.name, args=args, error=None if isinstance(b.input, dict) else "the inputs were not a JSON object"))
        return LlmStep(
            text=text, calls=calls, usage=_usage(resp.usage), model=resp.model, stop_reason=str(resp.stop_reason),
            assistant_message={"role": "assistant", "content": resp.content},
        )

    async def complete_json(self, system: str, prompt: str, schema: dict, max_tokens: int = 16000) -> JsonResult:
        resp = await self._create(
            system=[{"type": "text", "text": system}],
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        if resp.stop_reason == "refusal":
            raise LlmError("the model declined this request")
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LlmError("the model's answer was not valid JSON" + (" (cut off: raise LLM_MAX_TOKENS)" if resp.stop_reason == "max_tokens" else "")) from exc
        return JsonResult(data=data, usage=_usage(resp.usage), model=resp.model)
