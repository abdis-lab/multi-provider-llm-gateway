# Multi-Provider LLM Gateway

[![tests](https://github.com/abdis-lab/multi-provider-llm-gateway/actions/workflows/tests.yml/badge.svg)](https://github.com/abdis-lab/multi-provider-llm-gateway/actions/workflows/tests.yml)

AD331 Week 1 hands-on assignment. `UnifiedLLMGateway` gives one async streaming interface over
**OpenAI** and **Anthropic**. The app never sees provider-specific chunk formats. It only gets
`StreamChunk` objects, and the final chunk carries exact token counts, time to first token,
tokens per second and the cost in USD to six decimals.

## Architecture

```mermaid
sequenceDiagram
    participant U as User (Streamlit UI)
    participant G as UnifiedLLMGateway
    participant O as AsyncOpenAI
    participant A as AsyncAnthropic
    U->>G: stream(prompt, model, temperature)
    G->>G: provider_for(model) via pricing table
    alt OpenAI model
        G->>O: chat.completions.create(stream=True, include_usage=True)
        O-->>G: delta chunks (content may be None)
        O-->>G: usage-only tail chunk (choices = [])
    else Anthropic model
        G->>A: messages.create(stream=True)
        A-->>G: message_start (input tokens)
        A-->>G: content_block_delta (text)
        A-->>G: message_delta (output tokens), message_stop
    end
    G-->>U: StreamChunk(delta_text) for each text piece
    G-->>U: StreamChunk(is_final=True, telemetry)
```

```
multi-provider-llm-gateway/
├── pyproject.toml / requirements.txt
├── .env.example
├── Dockerfile / docker-compose.yml
├── ai_prompt_log.md
├── src/
│   ├── gateway.py    # UnifiedLLMGateway, provider adapters, error mapping, token counting
│   ├── schemas.py    # StreamChunk, ChunkTelemetry (Pydantic v2)
│   ├── pricing.py    # price table + Decimal cost math
│   ├── errors.py     # typed errors + key redaction
│   └── app.py        # Streamlit UI with live telemetry
└── tests/
    ├── conftest.py       # fake AsyncOpenAI / AsyncAnthropic streams with real event shapes
    ├── test_gateway.py   # Tests 1-3 plus TTFT, cost and client reuse checks
    └── test_security.py  # Tests 4-5 plus typed error mapping
```

Design points:
- **No blocking calls.** Only `AsyncOpenAI` and `AsyncAnthropic` are used, and the tests wait with `asyncio.sleep`.
- **Persistent clients.** Each client is created once per gateway and reused, so the HTTP connection pool is kept.
- **TTFT** is measured at the first non-empty text delta, not when the request is sent.
- **Cost** uses `Decimal`, then rounds to 6 decimals.
- **Errors** are mapped to `AuthenticationError`, `RateLimitExceededError`, `ProviderConnectionError` or `GatewayProviderError`. Every message is redacted, and the SDK traceback is not chained to the error the UI shows.

## Setup

Python 3.11+.

```bash
uv sync            # or: pip install -r requirements.txt
cp .env.example .env
# put your OPENAI_API_KEY and ANTHROPIC_API_KEY in .env (never commit .env)
```

## Run

```bash
streamlit run src/app.py      # web UI on http://localhost:8501
pytest -v                     # test suite (no API keys needed, fakes are used)
RUN_LIVE=1 pytest -v -k live  # optional: real OpenAI call to check tokens against tiktoken
docker compose up --build     # same UI in Docker, keys read from .env at run time
```

## Pricing matrix (USD per 1M tokens)

| Model | Provider | Input | Output |
|---|---|---|---|
| gpt-4o-mini | OpenAI | $0.15 | $0.60 |
| gpt-4o | OpenAI | $2.50 | $10.00 |
| claude-haiku-4-5 | Anthropic | $1.00 | $5.00 |
| claude-sonnet-4-5 | Anthropic | $3.00 | $15.00 |

The brief lists the Claude 3.5 models, which Anthropic has deprecated, so the current Haiku and
Sonnet models are used. Prices change, so check the providers' pricing pages and update
`src/pricing.py` if needed.

## Audit and verification summary

See [`ai_prompt_log.md`](ai_prompt_log.md). The code was written with Claude (AI). The log lists
the prompt, how the code handles each of the brief's four audit points, and the test that checks each one.

## Status

- Tests pass with fake provider clients. The tiktoken comparison test runs in GitHub Actions
  (it needs to download tiktoken data).
- Not yet run against the live OpenAI and Anthropic APIs, and no video walkthrough is included.
