"""Pydantic v2 models shared by the gateway, the UI and the tests."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Provider = Literal["openai", "anthropic"]


class ChunkTelemetry(BaseModel):
    """Metrics for one request. Only attached to the final chunk."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    ttft_ms: float = Field(ge=0, description="Time to the first non-empty text delta")
    latency_s: float = Field(ge=0, description="Request start to stream end")
    tokens_per_second: float = Field(ge=0, description="Output tokens / generation time")
    input_cost_usd: float = Field(ge=0)
    output_cost_usd: float = Field(ge=0)
    total_cost_usd: float = Field(ge=0)
    token_source: Literal["provider", "estimated"] = "provider"


class StreamChunk(BaseModel):
    """One normalized piece of a streamed answer, the same shape for every provider."""

    model_config = ConfigDict(frozen=True)

    delta_text: str = ""
    provider: Provider
    model: str
    is_final: bool = False
    telemetry: Optional[ChunkTelemetry] = None
