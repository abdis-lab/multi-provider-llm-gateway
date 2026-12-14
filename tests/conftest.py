"""Fake OpenAI and Anthropic async clients that replay real streaming event shapes."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest


class _AsyncStream:
    def __init__(self, items, delay=0.01):
        self._items = list(items)
        self._delay = delay

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self._items:
            await asyncio.sleep(self._delay)  # non-blocking, so TTFT and speed are measurable
            if isinstance(item, BaseException):
                raise item
            yield item


class FakeOpenAI:
    """Mimics AsyncOpenAI().chat.completions.create(stream=True, stream_options=...)."""

    def __init__(self, words, prompt_tokens=20, error=None):
        self.calls = []
        chunks = [NS(choices=[NS(delta=NS(content=None))], usage=None)]  # role-only first chunk
        chunks += [NS(choices=[NS(delta=NS(content=w))], usage=None) for w in words]
        # Usage-only tail: empty choices list, exactly like include_usage=True
        chunks.append(NS(choices=[], usage=NS(prompt_tokens=prompt_tokens, completion_tokens=len(words))))
        if error is not None:
            chunks.insert(2, error)
        self._chunks = chunks
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _AsyncStream(self._chunks)


class FakeAnthropic:
    """Mimics AsyncAnthropic().messages.create(stream=True) server-sent events."""

    def __init__(self, words, input_tokens=18, error=None):
        self.calls = []
        events = [
            NS(type="message_start", message=NS(usage=NS(input_tokens=input_tokens, output_tokens=1))),
            NS(type="content_block_start", index=0),
            NS(type="ping"),
        ]
        events += [NS(type="content_block_delta", delta=NS(type="text_delta", text=w)) for w in words]
        events += [
            NS(type="content_block_stop", index=0),
            NS(type="message_delta", usage=NS(output_tokens=len(words))),
            NS(type="message_stop"),
        ]
        if error is not None:
            events.insert(4, error)
        self._events = events
        self.messages = NS(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _AsyncStream(self._events)


@pytest.fixture
def words():
    return ["The ", "quick ", "brown ", "fox ", "jumps."]
