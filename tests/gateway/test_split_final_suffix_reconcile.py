"""Regression: an authoritative final that prefix-extends a SPLIT
delivery reconciles by suffix, not by full resend (PR 85796 review
round 2, finding 3).

The _FINAL_TEXT adoption guard refuses wholesale adoption on split
turns — correct (#78541: sealed heads would repeat inside the tail) but
previously absolute: a post-split recovery explanation never entered the
ledger, delivered_final_matches() reported a mismatch, and the gateway
resent the ENTIRE body+footer after the split chunks. Now the
prefix check allows the agent to strip the body before adding a footer
on a new line. Rewrites keep the full-resend fallback.
"""

import asyncio

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.waiting import async_wait_until


def _make_adapter():
    from gateway.platforms.base import BasePlatformAdapter, SendResult

    A = type("SplitAdapter", (BasePlatformAdapter,), {"MAX_MESSAGE_LENGTH": 4096})
    A.__abstractmethods__ = frozenset()
    a = A.__new__(A)
    a._typing_paused = set()
    a._fatal_error_message = None
    a.send_calls = []
    a.edit_calls = []

    async def _send(chat_id, content, reply_to=None, metadata=None, **kw):
        a.send_calls.append(content)
        return SendResult(success=True, message_id=f"m{len(a.send_calls)}")
    a.send = _send

    async def _edit(chat_id, message_id, content, **kw):
        a.edit_calls.append({"id": message_id, "content": content})
        return SendResult(success=True, message_id=message_id)
    a.edit_message = _edit
    return a


BODY = "the split answer body"
FOOTER = "\n\nNo reply: the stream ended before the response was complete."


def _consumer(adapter):
    cfg = StreamConsumerConfig(
        transport="edit", chat_type="dm",
        edit_interval=0.01, buffer_threshold=1, cursor="",
    )
    return GatewayStreamConsumer(adapter, "D1", cfg)


LONG_BODY = "Opening paragraph.\n" + "".join(f"Line {i}: enough text to split.\n" for i in range(160)) + "Last line."


async def _finish_split(streamed, final):
    adapter = _make_adapter()
    sc = _consumer(adapter)
    task = asyncio.create_task(sc.run())
    sc.on_delta(streamed)
    try:
        await async_wait_until(lambda: len(adapter.send_calls) >= 2, what="split reply on screen")
    finally:
        sc.finish(final)
        await asyncio.wait_for(task, timeout=5)
    return adapter, sc


class TestSplitSuffixReconcile:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("leading,trailing", [("", ""), ("\n\n", ""), ("", "  \n"), ("\n", "\n\n\n")])
    async def test_prefix_extending_final_delivers_only_suffix(self, leading, trailing):
        """Partial stream recovery strips the answer before appending its explanation."""
        final = LONG_BODY + FOOTER
        adapter, sc = await _finish_split(leading + LONG_BODY + trailing, final)

        assert sc.delivered_final_matches(final) is True
        payloads = adapter.send_calls + [edit["content"] for edit in adapter.edit_calls]
        assert sum("Opening paragraph." in text for text in payloads) == 1
        [with_footer] = [text for text in payloads if FOOTER.strip() in text]
        assert with_footer.endswith("Last line." + FOOTER)

    @pytest.mark.asyncio
    async def test_non_prefix_rewrite_keeps_mismatch(self):
        """Even a whitespace edit inside the sealed head requires a corrective send."""
        rewritten = LONG_BODY.replace("Opening paragraph.", "Opening  paragraph.") + FOOTER
        adapter, sc = await _finish_split("\n" + LONG_BODY + "  ", rewritten)
        assert sc.delivered_final_matches(rewritten) is False
        assert all(FOOTER.strip() not in edit["content"] for edit in adapter.edit_calls)

    @pytest.mark.asyncio
    async def test_unsplit_turn_adoption_unchanged(self):
        adapter = _make_adapter()
        sc = _consumer(adapter)
        task = asyncio.create_task(sc.run())
        sc.on_delta(BODY)
        await async_wait_until(lambda: adapter.send_calls, what="preview on screen")
        sc.finish(BODY + FOOTER)
        await task
        assert sc.delivered_final_matches(BODY + FOOTER) is True
