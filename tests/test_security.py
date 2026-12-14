import logging
from types import SimpleNamespace as NS

import pytest

from src.errors import (
    AuthenticationError,
    GatewayError,
    ProviderConnectionError,
    RateLimitExceededError,
    redact,
)
from src.gateway import UnifiedLLMGateway
from tests.conftest import FakeAnthropic, FakeOpenAI


FAKE_OPENAI_KEY = "sk-proj-THISISASECRET0123456789abcdef"
FAKE_ANTHROPIC_KEY = "sk-ant-api03-ANOTHERSECRET0123456789"


class APIStatusError(Exception):
    def __init__(self, msg, status_code):
        super().__init__(msg)
        self.status_code = status_code


class APIConnectionError(Exception):
    pass


# Test 4: Missing Key Handling
@pytest.mark.parametrize("model,env", [("gpt-4o-mini", "OPENAI_API_KEY"), ("claude-haiku-4-5", "ANTHROPIC_API_KEY")])
async def test_missing_key_raises_authentication_error(model, env, monkeypatch):
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(AuthenticationError, match=env):
        [c async for c in UnifiedLLMGateway().stream("hi", model)]


@pytest.mark.parametrize("bad", ["abc", "sk-short", "not a key at all 123456789"])
async def test_malformed_key_raises_authentication_error(bad, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", bad)
    with pytest.raises(AuthenticationError, match="malformed"):
        [c async for c in UnifiedLLMGateway().stream("hi", "gpt-4o-mini")]


# Test 5: Secret Redaction
async def test_exceptions_never_contain_the_key(words, monkeypatch, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI_KEY)
    boom = APIStatusError(f"Upstream said: bad request for key {FAKE_OPENAI_KEY}", 400)
    gw = UnifiedLLMGateway(openai_client=FakeOpenAI(words, error=boom))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(GatewayError) as info:
            [c async for c in gw.stream("hi", "gpt-4o-mini")]
    err = info.value
    for text in (str(err), repr(err), caplog.text):
        assert FAKE_OPENAI_KEY not in text
        assert "THISISASECRET" not in text
    assert err.__cause__ is None  # no SDK traceback chained to the user-facing error


def test_redact_handles_both_key_styles(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ANTHROPIC_KEY)
    out = redact(f"a={FAKE_OPENAI_KEY} b={FAKE_ANTHROPIC_KEY}")
    assert "SECRET" not in out and out.count("[REDACTED]") == 2


@pytest.mark.parametrize(
    "exc,expected",
    [
        (APIStatusError("invalid x-api-key", 401), AuthenticationError),
        (APIStatusError("slow down", 429), RateLimitExceededError),
        (APIConnectionError("connection reset"), ProviderConnectionError),
    ],
)
async def test_provider_errors_become_typed_errors(exc, expected, words):
    gw = UnifiedLLMGateway(anthropic_client=FakeAnthropic(words, error=exc))
    with pytest.raises(expected):
        [c async for c in gw.stream("hi", "claude-haiku-4-5")]
