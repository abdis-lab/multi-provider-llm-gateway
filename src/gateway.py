"""UnifiedLLMGateway: one async streaming interface over OpenAI and Anthropic.

Consumers only ever see StreamChunk objects. Provider differences (OpenAI's usage-only tail
chunk, Anthropic's message_start / content_block_delta / message_delta events) stay in here.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, AsyncGenerator, AsyncIterator, Callable, Optional

from .errors import (
    AuthenticationError,
    GatewayError,
    GatewayProviderError,
    ProviderConnectionError,
    RateLimitExceededError,
    redact,
)
from .pricing import cost_usd, provider_for
from .schemas import ChunkTelemetry, StreamChunk

log = logging.getLogger("gateway")

# Chat format overhead for one user message (per OpenAI's token counting guide):
# 3 tokens per message + 1 for the role + 3 to prime the reply.
CHAT_OVERHEAD_TOKENS = 7


def _encoding(model: str):
    """tiktoken encoding for a model, or None if tiktoken or its data is unavailable."""
    try:
        import tiktoken

        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("o200k_base")
    except Exception:  # offline machine, missing package, etc.
        return None


def count_tokens(text: str, model: str) -> tuple[int, bool]:
    """Return (token_count, exact). Falls back to ~4 chars per token if tiktoken can't load."""
    enc = _encoding(model)
    if enc is None:
        return max(1, round(len(text) / 4)), False
    return len(enc.encode(text)), True


def count_prompt_tokens(prompt: str, model: str) -> tuple[int, bool]:
    n, exact = count_tokens(prompt, model)
    return n + CHAT_OVERHEAD_TOKENS, exact


def _check_key(name: str, value: str, prefix: str) -> None:
    if not value:
        raise AuthenticationError(f"{name} is not set. Copy .env.example to .env and add your key.")
    if not value.startswith(prefix) or len(value) < 20 or any(c.isspace() for c in value):
        raise AuthenticationError(f"{name} looks malformed (expected a key starting with '{prefix}').")


def _map_error(exc: BaseException, provider: str) -> GatewayError:
    """Turn any SDK or network exception into a typed, redacted gateway error."""
    if isinstance(exc, GatewayError):
        return exc
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    msg = redact(f"{provider}: {name}: {exc}")
    if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return AuthenticationError(f"{provider} rejected the API key.", provider)
    if status == 429 or "RateLimit" in name:
        return RateLimitExceededError(f"{provider} rate limit hit. Wait and retry.", provider)
    if "Connection" in name or "Timeout" in name:
        return ProviderConnectionError(f"Could not reach {provider}. Check the network.", provider)
    return GatewayProviderError(msg, provider)


class UnifiedLLMGateway:
    """Async streaming gateway with persistent, connection-pooled clients.

    Clients are created once per gateway (lazily, on first use of that provider) and then
    reused, so httpx keeps its connection pool. Pass fake clients in tests.
    """

    def __init__(
        self,
        openai_client: Any = None,
        anthropic_client: Any = None,
        max_tokens: int = 1024,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._openai = openai_client
        self._anthropic = anthropic_client
        self.max_tokens = max_tokens
        self._clock = clock

    # ---------- client setup ----------
    def _openai_client(self):
        if self._openai is None:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            _check_key("OPENAI_API_KEY", key, "sk-")
            from openai import AsyncOpenAI

            self._openai = AsyncOpenAI(api_key=key, max_retries=2, timeout=60.0)
        return self._openai

    def _anthropic_client(self):
        if self._anthropic is None:
            key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            _check_key("ANTHROPIC_API_KEY", key, "sk-ant-")
            from anthropic import AsyncAnthropic

            self._anthropic = AsyncAnthropic(api_key=key, max_retries=2, timeout=60.0)
        return self._anthropic

    # ---------- provider adapters: yield ("text", str) or ("usage", (in, out)) ----------
    async def _openai_events(self, prompt: str, model: str, temperature: float) -> AsyncIterator[tuple]:
        client = self._openai_client()
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_completion_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                yield ("usage", (usage.prompt_tokens, usage.completion_tokens))
            # The usage tail chunk has an empty choices list, and content can be None.
            if not getattr(chunk, "choices", None):
                continue
            text = chunk.choices[0].delta.content
            if text:
                yield ("text", text)

    async def _anthropic_events(self, prompt: str, model: str, temperature: float) -> AsyncIterator[tuple]:
        client = self._anthropic_client()
        stream = await client.messages.create(
            model=model,
            max_tokens=self.max_tokens,
            temperature=min(temperature, 1.0),  # Anthropic accepts 0-1
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        input_tokens, output_tokens = 0, 0
        async for event in stream:
            etype = getattr(event, "type", "")
            if etype == "message_start":
                usage = event.message.usage
                input_tokens = usage.input_tokens or 0
                output_tokens = getattr(usage, "output_tokens", 0) or 0
            elif etype == "content_block_delta":
                delta = event.delta
                if getattr(delta, "type", "") == "text_delta" and delta.text:
                    yield ("text", delta.text)
            elif etype == "message_delta":
                usage = getattr(event, "usage", None)
                if usage is not None and usage.output_tokens is not None:
                    output_tokens = usage.output_tokens  # cumulative count
            # content_block_start / content_block_stop / message_stop / ping carry no text
        yield ("usage", (input_tokens, output_tokens))

    # ---------- public API ----------
    async def stream(
        self, prompt: str, model: str, temperature: float = 0.7
    ) -> AsyncGenerator[StreamChunk, None]:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt is empty.")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")
        provider = provider_for(model)
        events = self._openai_events if provider == "openai" else self._anthropic_events

        start = self._clock()
        first_token_at: Optional[float] = None
        usage: Optional[tuple[int, int]] = None
        text_parts: list[str] = []

        try:
            async for kind, value in events(prompt, model, temperature):
                if kind == "usage":
                    usage = value
                    continue
                if first_token_at is None:
                    first_token_at = self._clock()  # first non-empty delta, not the handshake
                text_parts.append(value)
                yield StreamChunk(delta_text=value, provider=provider, model=model)
        except GatewayError:
            raise
        except Exception as exc:  # SDK, network or parsing failure
            err = _map_error(exc, provider)
            log.warning("stream failed: %s", err)  # already redacted
            raise err from None

        end = self._clock()
        full_text = "".join(text_parts)
        token_source = "provider"
        if usage is None or (usage[0] == 0 and usage[1] == 0):
            token_source = "estimated"
            usage = (count_prompt_tokens(prompt, model)[0], count_tokens(full_text, model)[0])
        input_tokens, output_tokens = usage

        latency = max(end - start, 0.0)
        ttft = (first_token_at - start) if first_token_at is not None else latency
        gen_time = (end - first_token_at) if first_token_at is not None else latency
        if gen_time <= 0:
            gen_time = latency
        tps = output_tokens / gen_time if gen_time > 0 else 0.0
        in_cost, out_cost, total_cost = cost_usd(model, input_tokens, output_tokens)

        yield StreamChunk(
            provider=provider,
            model=model,
            is_final=True,
            telemetry=ChunkTelemetry(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                ttft_ms=round(ttft * 1000, 1),
                latency_s=round(latency, 3),
                tokens_per_second=round(tps, 2),
                input_cost_usd=in_cost,
                output_cost_usd=out_cost,
                total_cost_usd=total_cost,
                token_source=token_source,
            ),
        )

    async def complete(self, prompt: str, model: str, temperature: float = 0.7) -> tuple[str, ChunkTelemetry]:
        """Convenience: collect the whole stream."""
        parts, telemetry = [], None
        async for chunk in self.stream(prompt, model, temperature):
            parts.append(chunk.delta_text)
            if chunk.is_final:
                telemetry = chunk.telemetry
        return "".join(parts), telemetry
