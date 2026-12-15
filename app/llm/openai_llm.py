"""
OpenAI models, or a local model on Ollama ($0 per request; e.g. qwen3:8b) through Ollama's OpenAI-compatible API.
Function calling: the skills are the tools. LLM_PROVIDER=openai (OPENAI_API_KEY) or LLM_PROVIDER=ollama.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional

from .. import config
from .base import JsonResult, LlmError, LlmStep, ToolCall, ToolResult, ToolSpec, Usage

DEFAULTS = {"openai": "gpt-4o", "ollama": "qwen3:8b"}


class OpenAILLM:
    def __init__(self, provider: str = "openai", model: str = "", max_tokens: int = config.LLM_MAX_TOKENS, client: Any = None) -> None:
        self.provider = provider
        self.model = model or DEFAULTS[provider]
        self.max_tokens = max_tokens
        if client is None:
            from openai import AsyncOpenAI

            if provider == "ollama":
                client = AsyncOpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama", timeout=config.LLM_TIMEOUT_SECONDS)
            else:
                client = AsyncOpenAI(timeout=config.LLM_TIMEOUT_SECONDS)
        self.client = client

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def tool_results_message(self, results: List[ToolResult], note: Optional[str] = None) -> List[dict]:
        out: List[dict] = [{"role": "tool", "tool_call_id": r.call_id, "content": ("ERROR: " if r.is_error else "") + r.text} for r in results]
        if note:
            out.append({"role": "user", "content": note})
        return out

    async def _create(self, **kwargs) -> Any:
        from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

        try:
            return await self.client.chat.completions.create(model=self.model, max_tokens=self.max_tokens, **kwargs)
        except AuthenticationError as exc:
            raise LlmError(f"the {self.provider} API key is missing or wrong") from exc
        except RateLimitError as exc:
            raise LlmError(f"the {self.provider} API is rate-limiting this key; try again in a minute") from exc
        except APIStatusError as exc:
            raise LlmError(f"the {self.provider} API answered {exc.status_code}") from exc
        except APIConnectionError as exc:
            raise LlmError(f"the {self.provider} API could not be reached ({'is Ollama running?' if self.provider == 'ollama' else 'network'})") from exc

    @staticmethod
    def _usage(u: Any) -> Usage:
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0 if u else 0
        prompt = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
        return Usage(input_tokens=prompt - cached, output_tokens=int(getattr(u, "completion_tokens", 0) or 0) if u else 0, cache_read_tokens=cached)

    async def step(self, system: str, messages: List[Any], tools: List[ToolSpec]) -> LlmStep:
        flat: List[dict] = [{"role": "system", "content": system}]
        for m in messages:
            flat.extend(m if isinstance(m, list) else [m])
        resp = await self._create(
            messages=flat,
            tools=[{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}} for t in tools],
        )
        choice = resp.choices[0]
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                err = None if isinstance(args, dict) else "the inputs were not a JSON object"
            except json.JSONDecodeError:
                args, err = {}, "the inputs were not valid JSON"
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args if isinstance(args, dict) else {}, error=err))
        assistant = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in msg.tool_calls
            ]
        return LlmStep(
            text=(msg.content or "").strip(), calls=calls, usage=self._usage(resp.usage), model=resp.model or self.model,
            stop_reason=str(choice.finish_reason), assistant_message=assistant,
        )

    async def complete_json(self, system: str, prompt: str, schema: dict, max_tokens: int = 16000) -> JsonResult:
        resp = await self._create(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        )
        text = resp.choices[0].message.content or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LlmError("the model's answer was not valid JSON") from exc
        return JsonResult(data=data, usage=self._usage(resp.usage), model=resp.model or self.model)
