"""USD prices per 1,000,000 tokens, and exact cost math.

Prices are from the providers' public pricing pages. Check them before you trust the
dollar figures, because providers change prices. Cost is computed with Decimal so that
fractions of a cent are not lost to float rounding, then rounded to 6 decimal places.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from .schemas import Provider

# model id -> (provider, input $/1M tokens, output $/1M tokens)
PRICING: dict[str, tuple[Provider, Decimal, Decimal]] = {
    "gpt-4o-mini": ("openai", Decimal("0.15"), Decimal("0.60")),
    "gpt-4o": ("openai", Decimal("2.50"), Decimal("10.00")),
    # Claude 3.5 models from the brief are deprecated, so the current equivalents are used.
    "claude-haiku-4-5": ("anthropic", Decimal("1.00"), Decimal("5.00")),
    "claude-sonnet-4-5": ("anthropic", Decimal("3.00"), Decimal("15.00")),
}

_MILLION = Decimal(1_000_000)
_SIX_PLACES = Decimal("0.000001")


class UnknownModelError(ValueError):
    pass


def provider_for(model: str) -> Provider:
    try:
        return PRICING[model][0]
    except KeyError:
        raise UnknownModelError(f"Model '{model}' is not in the pricing table") from None


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> tuple[float, float, float]:
    """Return (input_cost, output_cost, total_cost), each rounded to 6 decimals."""
    if model not in PRICING:
        raise UnknownModelError(f"Model '{model}' is not in the pricing table")
    _, in_rate, out_rate = PRICING[model]
    in_cost = Decimal(input_tokens) * in_rate / _MILLION
    out_cost = Decimal(output_tokens) * out_rate / _MILLION
    total = in_cost + out_cost

    def q(d: Decimal) -> float:
        return float(d.quantize(_SIX_PLACES, rounding=ROUND_HALF_UP))

    return q(in_cost), q(out_cost), q(total)


def models_for(provider: Provider) -> list[str]:
    return [m for m, (p, _, _) in PRICING.items() if p == provider]
