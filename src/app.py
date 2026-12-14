"""Streamlit UI: pick a provider and model, stream the answer, watch live telemetry.

Run:  streamlit run src/app.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.errors import GatewayError  # noqa: E402
from src.gateway import UnifiedLLMGateway, count_tokens  # noqa: E402
from src.pricing import PRICING, models_for  # noqa: E402

st.set_page_config(page_title="Multi-Provider LLM Gateway", page_icon="⚡", layout="wide")


@st.cache_resource
def get_gateway() -> UnifiedLLMGateway:
    # One gateway per server process, so the SDK clients and their connection pools persist.
    return UnifiedLLMGateway()


@st.cache_resource
def get_loop() -> asyncio.AbstractEventLoop:
    # The async clients are bound to the loop they first ran on, so reuse one loop.
    return asyncio.new_event_loop()


st.title("⚡ Multi-Provider LLM Gateway")
st.caption("One async streaming interface over OpenAI and Anthropic, with live token and cost telemetry.")

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Provider", ["openai", "anthropic"])
    model = st.selectbox("Model", models_for(provider))
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    _, in_rate, out_rate = PRICING[model]
    st.caption(f"Pricing: ${in_rate} in / ${out_rate} out per 1M tokens")
    st.divider()
    st.header("Live telemetry")
    m_ttft = st.empty()
    m_tps = st.empty()
    m_tokens = st.empty()
    m_cost = st.empty()
    m_note = st.empty()

prompt = st.text_area("Prompt", "Explain in three sentences why streaming makes chat apps feel faster.", height=120)
go = st.button("Send", type="primary")
out = st.empty()


def show(ttft="—", tps="—", tokens="—", cost="—"):
    m_ttft.metric("Time to first token", ttft)
    m_tps.metric("Speed", tps)
    m_tokens.metric("Tokens (prompt / completion)", tokens)
    m_cost.metric("Cost (USD)", cost)


show()

if go:
    gateway = get_gateway()

    async def run():
        text, started, first = "", time.perf_counter(), None
        async for chunk in gateway.stream(prompt, model, temperature):
            if chunk.delta_text:
                if first is None:
                    first = time.perf_counter()
                    m_ttft.metric("Time to first token", f"{(first - started) * 1000:.0f} ms")
                text += chunk.delta_text
                out.markdown(text + " ▌")
                so_far = count_tokens(text, model)[0]
                elapsed = max(time.perf_counter() - first, 1e-6)
                m_tps.metric("Speed", f"{so_far / elapsed:.1f} tok/s (live)")
            if chunk.is_final:
                t = chunk.telemetry
                out.markdown(text)
                show(
                    f"{t.ttft_ms:.0f} ms",
                    f"{t.tokens_per_second:.1f} tok/s",
                    f"{t.input_tokens} / {t.output_tokens}",
                    f"${t.total_cost_usd:.6f}",
                )
                m_note.caption(f"Latency {t.latency_s:.2f}s · tokens from {t.token_source}")

    try:
        get_loop().run_until_complete(run())
    except GatewayError as e:
        # Typed, already-redacted error. The app keeps running.
        st.error(f"{type(e).__name__}: {e}")
    except ValueError as e:
        st.warning(str(e))
