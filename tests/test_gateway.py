import os

import pytest

from src.gateway import CHAT_OVERHEAD_TOKENS, UnifiedLLMGateway, _encoding, count_prompt_tokens
from src.pricing import cost_usd
from src.schemas import StreamChunk
from tests.conftest import FakeAnthropic, FakeOpenAI



# Test 1: Unified Stream Protocol
@pytest.mark.parametrize("model", ["gpt-4o-mini", "claude-haiku-4-5"])
async def test_unified_stream_protocol(model, words):
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words), anthropic_client=FakeAnthropic(words))
    chunks = [c async for c in gw.stream("Say something", model)]
    assert all(isinstance(c, StreamChunk) for c in chunks)
    assert "".join(c.delta_text for c in chunks) == "The quick brown fox jumps."
    assert [c.is_final for c in chunks].count(True) == 1 and chunks[-1].is_final
    assert all(c.telemetry is None for c in chunks[:-1])
    assert {c.provider for c in chunks} == {"openai" if model.startswith("gpt") else "anthropic"}


async def test_openai_usage_tail_and_none_content_do_not_crash(words):
    fake = FakeOpenAI(words, prompt_tokens=33)
    gw = UnifiedLLMGateway(openai_client=fake)
    text, tel = await gw.complete("hi", "gpt-4o-mini")
    assert text == "The quick brown fox jumps."
    assert (tel.input_tokens, tel.output_tokens) == (33, 5)
    assert fake.calls[0]["stream_options"] == {"include_usage": True}


async def test_anthropic_tokens_come_from_message_start_and_message_delta(words):
    gw = UnifiedLLMGateway(anthropic_client=FakeAnthropic(words, input_tokens=18))
    _, tel = await gw.complete("hi", "claude-haiku-4-5")
    assert (tel.input_tokens, tel.output_tokens) == (18, 5)
    assert tel.token_source == "provider"


# Test 2: Token Count Validation (50 words, +/-10% of tiktoken)
async def test_prompt_tokens_match_tiktoken_within_10_percent(words):
    if _encoding("gpt-4o-mini") is None:
        pytest.skip("tiktoken data not available offline; runs in CI")
    prompt = " ".join(f"word{i}" for i in range(50))
    expected, exact = count_prompt_tokens(prompt, "gpt-4o-mini")
    assert exact
    # The fake provider reports what OpenAI would bill: content tokens + chat overhead
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words, prompt_tokens=expected))
    _, tel = await gw.complete(prompt, "gpt-4o-mini")
    assert abs(tel.input_tokens - expected) <= 0.10 * expected
    assert expected > 50 + CHAT_OVERHEAD_TOKENS - 1


@pytest.mark.skipif(not os.getenv("RUN_LIVE"), reason="set RUN_LIVE=1 with a real OPENAI_API_KEY")
async def test_live_openai_prompt_tokens_match_tiktoken():
    prompt = " ".join(f"word{i}" for i in range(50))
    expected, _ = count_prompt_tokens(prompt, "gpt-4o-mini")
    _, tel = await UnifiedLLMGateway(max_tokens=16).complete(prompt, "gpt-4o-mini", 0)
    assert abs(tel.input_tokens - expected) <= 0.10 * expected


# Test 3: Telemetry Sanity
@pytest.mark.parametrize("model", ["gpt-4o", "claude-sonnet-4-5"])
async def test_telemetry_sanity(model, words):
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words), anthropic_client=FakeAnthropic(words))
    _, tel = await gw.complete("hi", model)
    assert tel.total_cost_usd > 0
    assert tel.tokens_per_second > 0
    assert tel.ttft_ms > 0
    assert tel.ttft_ms <= tel.latency_s * 1000
    assert tel.total_tokens == tel.input_tokens + tel.output_tokens


async def test_ttft_measures_first_text_not_handshake(words):
    """Clock ticks: start=0, first text=5, end=9. TTFT must be 5000 ms, not 0."""
    ticks = iter([0.0, 5.0, 9.0])
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words), clock=lambda: next(ticks))
    _, tel = await gw.complete("hi", "gpt-4o-mini")
    assert tel.ttft_ms == 5000.0
    assert tel.latency_s == 9.0
    assert tel.tokens_per_second == round(5 / 4.0, 2)


def test_cost_is_exact_to_six_decimals():
    # gpt-4o-mini: 123 * 0.15/1M + 45 * 0.60/1M = 0.00001845 + 0.000027 = 0.00004545
    assert cost_usd("gpt-4o-mini", 123, 45) == (0.000018, 0.000027, 0.000045)
    # 1M input tokens of claude-sonnet-4-5 is exactly $3
    assert cost_usd("claude-sonnet-4-5", 1_000_000, 0)[2] == 3.0


async def test_clients_are_reused_not_rebuilt(words):
    fake = FakeOpenAI(words)
    gw = UnifiedLLMGateway(openai_client=fake)
    await gw.complete("a", "gpt-4o-mini")
    await gw.complete("b", "gpt-4o-mini")
    assert gw._openai_client() is fake and len(fake.calls) == 2


async def test_bad_inputs_rejected(words):
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words))
    with pytest.raises(ValueError):
        [c async for c in gw.stream("   ", "gpt-4o-mini")]
    with pytest.raises(ValueError):
        [c async for c in gw.stream("hi", "not-a-model")]
