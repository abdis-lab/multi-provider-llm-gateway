# AI Prompt and Audit Log

- **Assistant used:** Claude (Anthropic), in an agentic coding session
- **What it wrote:** all of `src/` and `tests/`, plus the README, Dockerfile and workflow
- **Honest note:** the code was generated in one session and checked against the brief's
  audit list while it was written. No separate first draft was saved, so there is no
  before-and-after diff of an earlier AI draft in this log.

## 1. Prompt

The sample prompt from the assignment brief, used as given, with the current Claude model
names swapped in because the Claude 3.5 models are deprecated:

```text
You are an expert Python AI Infrastructure Engineer. I need an asynchronous, streaming
multi-provider SDK wrapper supporting both OpenAI (gpt-4o-mini, gpt-4o) and Anthropic.
Requirements: Python 3.11+, typed with Pydantic v2. A unified class UnifiedLLMGateway with
async def stream(self, prompt: str, model: str, temperature: float = 0.7)
    -> AsyncGenerator[StreamChunk, None].
Use official async clients (AsyncOpenAI and AsyncAnthropic).
StreamChunk: delta_text, provider, model, is_final, telemetry: Optional[ChunkTelemetry].
Hide the chunk differences between OpenAI and Anthropic from the consumer.
Static pricing dictionary in USD per 1,000,000 input and output tokens.
OpenAI: stream_options={"include_usage": True} and tiktoken for prompt token verification.
Anthropic: input tokens from message_start, output tokens accumulated from stream events.
On the final chunk: exact input and output tokens, latency, TTFT, tokens per second, cost.
Typed exceptions for rate limits, invalid keys and connection errors. Never leak API keys or
raw stack traces. Split into schemas.py, pricing.py and gateway.py.
```

## 2. Check against the brief's audit points

| Audit point from the brief | What the code does | Test that checks it |
|---|---|---|
| Async event loop blocking (sync client, blocking sleep) | Only `AsyncOpenAI` / `AsyncAnthropic`; timing uses `time.perf_counter`, no sleeps | all tests run on fake async streams |
| OpenAI final chunk: `choices == []` and `delta.content is None` | Usage is read from any chunk that has it; chunks with no choices are skipped; `None` content is skipped | `test_openai_usage_tail_and_none_content_do_not_crash` |
| Anthropic event types | `message_start` gives input tokens, `content_block_delta` with `text_delta` gives text, `message_delta` gives the cumulative output count; `ping` and block start/stop are ignored | `test_anthropic_tokens_come_from_message_start_and_message_delta` |
| TTFT measured from the handshake | TTFT is stamped at the first non-empty text delta | `test_ttft_measures_first_text_not_handshake` |
| Float rounding in cost | `Decimal` math, rounded to 6 places | `test_cost_is_exact_to_six_decimals` |
| Clients rebuilt on every call | One client per provider per gateway, created on first use, then reused | `test_clients_are_reused_not_rebuilt` |
| Key leaks in errors and logs | `redact()` on every error message and repr; SDK cause is not chained | `test_exceptions_never_contain_the_key` |

## 3. Other choices in the code

- Anthropic only accepts temperature from 0 to 1, so the gateway caps it at 1.0 for Anthropic.
- The UI keeps one event loop alive, because async SDK clients are tied to the loop they first ran on.
- If a provider sends no usage numbers, the gateway estimates them with tiktoken and marks
  `token_source="estimated"` instead of reporting zero.

## 4. What was not verified

- No call has been made to the live OpenAI or Anthropic APIs yet.
- The tiktoken comparison test is skipped offline and runs in GitHub Actions.
