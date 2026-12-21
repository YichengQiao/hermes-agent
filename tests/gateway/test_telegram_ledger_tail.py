"""Split finals advance through ledger recovery without replaying the visible head (#171240)."""
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.platforms.split_delivery import send_claimed, split_checkpoint
from tests.gateway import test_delivery_ledger as ledger
from tests.gateway.test_telegram_split_send_flood import _FloodError, _adapter, _three_chunk_text


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["timer", "restart", "flood"])
async def test_recover_split_final_after_later_chunk_fails(monkeypatch, recovery):
    error = pytest.importorskip("telegram.error")
    monkeypatch.setattr("gateway.platforms.base.asyncio.sleep", AsyncMock())
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (123, 456))
    # Compare the actual MarkdownV2 bytes with an uninterrupted delivery. Re-splitting the
    # original with a recovery marker would shift the boundaries and escape them twice.
    content = "**Report** (part 1)\n" + _three_chunk_text()
    reference = AsyncMock(return_value=MagicMock(message_id=1))
    assert (await _adapter(reference).send("4242", content)).success
    expected = [call.kwargs["text"] for call in reference.await_args_list]
    assert len(expected) == 3
    accepted, refused, routes = [], [], []
    blocked = expected[1]

    async def send_message(text, **kwargs):
        if text == blocked:
            refused.append(text)
            if recovery == "flood" and blocked == expected[1]:
                raise _FloodError(120)
            raise error.NetworkError("Internal Server Error")
        accepted.append(text)
        routes.append((kwargs.get("message_thread_id"), kwargs.get("reply_to_message_id")))
        return MagicMock(message_id=len(accepted))

    bot = AsyncMock(side_effect=send_message)
    adapter = _adapter(bot)
    event = MessageEvent(text="send the report", message_id="101", source=adapter.build_source(
        chat_id="4242", chat_type="dm", user_id="4242", thread_id="88"))
    key = "agent:main:telegram:dm:4242"
    metadata = {"thread_id": "88", "telegram_dm_topic_reply_fallback": True,
                "telegram_reply_to_message_id": "101", "direct_messages_topic_id": "88",
                "unrelated": "do not persist"}
    result, _ = await adapter.send_final_ledgered(event, key, content, metadata, reply_to=None)
    assert not result.success and refused
    assert accepted == expected[:1]  # no spurious whole-reply failure notice
    if recovery == "flood":
        assert dl.sweep_failed_for_runtime("telegram", now=time.time() + 60) == []
        adapter._telegram_send_cooldown_until.clear()
        claims = dl.sweep_failed_for_runtime("telegram", now=time.time() + 130)
    elif recovery == "restart":
        adapter = _adapter(bot)
        monkeypatch.setattr(dl, "_owner_alive", lambda *args: False)
        claims = dl.sweep_recoverable(now=time.time() + 90)
    else:
        assert len(refused) > 1
        claims = dl.sweep_failed_for_runtime("telegram", now=time.time() + 90)
    assert len(claims) == 1 and claims[0]["content"] == content
    assert "do not persist" not in claims[0]["split_resume"]
    runner = ledger.TestGatewayRedeliverySweep._runner()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._arm_flood_timers_for_waiting_rows = AsyncMock()
    # This recovery makes progress, then fails again. Only the third chunk is still owed.
    blocked = expected[2]
    assert await runner._redeliver_claimed_obligations(claims) == 0
    assert accepted == expected[:2]
    blocked = None
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 300)
    assert await runner._redeliver_claimed_obligations(claimed) == 1
    assert accepted == expected
    assert routes == [(88, 101)] * 3
    assert dl.sweep_failed_for_runtime("telegram", now=time.time() + 600) == []


@pytest.mark.asyncio
async def test_ambiguous_or_incompatible_recovery_keeps_the_marked_full_send():
    adapter = _adapter(AsyncMock())
    raw = dict(partial_overflow=True, delivered_chunks=1, total_chunks=2,
               delivered_message_ids=["1"], undelivered_chunks=["tail"])
    failed = SendResult(success=False, raw_response=raw)
    checkpoint = split_checkpoint(adapter, failed, None)
    assert checkpoint
    raw["delivery_uncertain"] = True
    assert split_checkpoint(adapter, failed, None) is None
    other = MagicMock()
    other.send = AsyncMock(return_value=SendResult(success=True))
    row = {"split_resume": checkpoint, "chat_id": "4242"}
    marked = dl.RECOVERED_MARKER + "head and tail"
    await send_claimed(other, row, marked, None)
    other.send.assert_awaited_once_with(chat_id="4242", content=marked, metadata=None)
    adapter._send_path_degraded = True
    delayed = await send_claimed(adapter, row, marked, None)
    assert delayed.error == "send_path_degraded" and delayed.split_resume == checkpoint
    adapter._bot.send_message.assert_not_awaited()
