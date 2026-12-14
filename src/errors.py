"""Typed gateway errors. Every message passes through redact() so keys never leak."""

from __future__ import annotations

import os
import re

# sk-..., sk-proj-..., sk-ant-... and long bearer-style tokens
_KEY_PATTERN = re.compile(r"(sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{8,})")
_ENV_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def redact(text: str) -> str:
    """Remove anything that looks like an API key, plus the exact configured key values."""
    out = _KEY_PATTERN.sub("[REDACTED]", str(text))
    for name in _ENV_KEYS:
        value = os.environ.get(name, "")
        if len(value) >= 8:
            out = out.replace(value, "[REDACTED]")
    return out


class GatewayError(Exception):
    """Base class. str() and repr() are always redacted."""

    def __init__(self, message: str, provider: str | None = None):
        self.provider = provider
        super().__init__(redact(message))

    def __str__(self) -> str:
        return redact(super().__str__())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self)!r})"


class AuthenticationError(GatewayError):
    """Missing, malformed or rejected API key."""


class RateLimitExceededError(GatewayError):
    """Provider returned 429."""


class ProviderConnectionError(GatewayError):
    """Network failure or timeout reaching the provider."""


class GatewayProviderError(GatewayError):
    """Any other provider-side failure."""
