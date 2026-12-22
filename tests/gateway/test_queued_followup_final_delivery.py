"""Queued-follow-up lane: the fallback first-response send and the normal completion send share one
"already delivered" source of truth (#81052).

With streaming disabled (the shipped default) there is never a stream consumer, so the queued
lane always sends the first turn's final itself before running the follow-up. When the lane then
hands the FIRST turn's result back (the follow-up's text was refused), the normal completion path
must not send that text — or its attachments — a second time, and must still send them when the
queued lane's own send was refused.
"""

import pytest

from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType, SessionSource
from gateway.run import GatewayRunner
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _make_runner, _run_with_agent

_SESSION_KEY = "agent:main:telegram:group:-1001:17585"


class _DocCaptureAdapter(ProgressCaptureAdapter):
    """Capture document uploads so a double MEDIA delivery is visible."""

    def __init__(self, platform=Platform.TELEGRAM):
        super().__init__(platform=platform)
        self.documents = []

    async def send_document(self, chat_id, file_path, caption=None, file_name=None,
                            reply_to=None, metadata=None, **kwargs) -> SendResult:
        self.documents.append(file_path)
        return SendResult(success=True, message_id="doc-1")


class _RefusingDocCaptureAdapter(_DocCaptureAdapter):
    """Every send is refused (flood control, retries exhausted): a SendResult, not an exception."""

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)
        return SendResult(success=False, error="flood control", retryable=False)


def _agent_returning(text):
    class _Agent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
            return {"final_response": text, "messages": [], "api_calls": 1}

    return _Agent


async def _none():
    return None


async def _run_with_refused_followup(monkeypatch, tmp_path, agent_cls, adapter_cls):
    """First turn answers, the queued follow-up's text is refused: the lane hands back the FIRST
    turn's result, which is the object the completion send then acts on."""
    monkeypatch.setattr(
        GatewayRunner, "_expand_inbound_context_references",
        lambda self, source, session_key, message_text: _none(),
    )
    return await _run_with_agent(
        monkeypatch, tmp_path, agent_cls, session_id="sess-refused-followup",
        pending_text="@file:/etc/shadow please", adapter_cls=adapter_cls,
    )


async def _completion_seam(adapter, agent_result, response):
    """Run the result through ``_hmwa_deliver_turn_response`` — the seam that decides whether the
    caller sends the body again. Returns the text the caller would send (None = suppressed)."""
    runner = _make_runner(adapter)
    source = SessionSource(
        platform=adapter.platform, chat_id="-1001", chat_type="group", thread_id="17585",
    )
    event = MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="1")

    class _Entry:
        session_id = "s1"

    return await runner._hmwa_deliver_turn_response(
        event, source, _Entry(), _SESSION_KEY, None, agent_result, [], response, None, False,
    )


@pytest.mark.asyncio
async def test_queued_lane_delivers_text_and_media_exactly_once(monkeypatch, tmp_path):
    """Single delivery: the queued lane sends the text and uploads the attachment, and the
    completion seam re-sends neither."""
    doc = tmp_path / "report.pdf"
    doc.write_text("x", encoding="utf-8")
    final = f"answer 1\n\nMEDIA: {doc}"
    adapter, result = await _run_with_refused_followup(
        monkeypatch, tmp_path, _agent_returning(final), _DocCaptureAdapter,
    )

    assert [c["content"] for c in adapter.sent] == ["answer 1"]
    assert adapter.documents == [str(doc)]
    assert result["final_response"] == final

    assert await _completion_seam(adapter, result, final) is None
    assert len(adapter.sent) == 1
    assert adapter.documents == [str(doc)]


@pytest.mark.asyncio
async def test_refused_queued_send_leaves_the_completion_send_as_the_fallback(monkeypatch, tmp_path):
    """A refused queued send (``SendResult.success`` False) must NOT mark the turn delivered: the
    completion seam is the only remaining send, and suppressing it loses the answer entirely."""
    doc = tmp_path / "report.pdf"
    doc.write_text("x", encoding="utf-8")
    final = f"answer 1\n\nMEDIA: {doc}"
    adapter, result = await _run_with_refused_followup(
        monkeypatch, tmp_path, _agent_returning(final), _RefusingDocCaptureAdapter,
    )

    # Attempted (and retried) but never accepted by the platform.
    assert adapter.sent and {c["content"] for c in adapter.sent} == {"answer 1"}
    # The text never landed, so its attachments wait for the completion send too.
    assert adapter.documents == []
    assert not result.get("already_sent")

    assert await _completion_seam(adapter, result, final) == final


@pytest.mark.asyncio
@pytest.mark.parametrize("followup_refused", [False, True])
async def test_queued_partial_final_resumes_once(monkeypatch, tmp_path, followup_refused):
    """A queued turn and normal completion must not both send the head before the timer fires."""
    import time

    from gateway import delivery_ledger as ledger
    from gateway.platforms.base_split_send import send_split

    monkeypatch.setattr(ledger, "_db_path", lambda: tmp_path / "deliveries.db")
    monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
    monkeypatch.setattr(ledger, "_PARTIAL_SENDS", {})
    monkeypatch.setattr(ledger, "_owner_stamp", lambda: (123, 456))
    attempts, accepted = [], []

    class SplitAdapter(_DocCaptureAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            async def send_chunk(chunk, index):
                attempts.append(chunk)
                if len(attempts) == 2:
                    return SendResult(success=False, error="flood_control:120.0", retry_after=120)
                accepted.append(chunk)
                return SendResult(success=True, message_id=str(len(attempts)))

            return await send_split(content.split(), send_chunk)

    final = "one two three"
    if followup_refused:
        adapter, result = await _run_with_refused_followup(
            monkeypatch, tmp_path, _agent_returning(final), SplitAdapter,
        )
    else:
        adapter, result = await _run_with_agent(
            monkeypatch, tmp_path, _agent_returning(final), session_id="sess-admitted",
            pending_text="continue", adapter_cls=SplitAdapter,
        )
    assert attempts == ["one", "two"]
    assert accepted == ["one"]
    assert ledger.pending_retries()
    assert not ledger.sweep_failed_for_runtime("telegram")

    # Use the same final-send bracket the caller uses if completion returns a body.
    # An admitted follow-up replaces the first result. Only a refused one hands it back.
    if followup_refused and (body := await _completion_seam(adapter, result, final)):
        source = SessionSource(
            platform=adapter.platform, chat_id="-1001", chat_type="group", thread_id="17585",
        )
        await adapter.send_final_ledgered(
            MessageEvent(text="hello", source=source), _SESSION_KEY, body, {}, reply_to=None,
        )
    assert accepted == ["one"], attempts

    (row,) = ledger.sweep_failed_for_runtime("telegram", now=time.time() + 200)
    resumed = await GatewayRunner._send_obligation(adapter, row, row["marker"] + row["content"])
    assert resumed.success
    assert attempts == ["one", "two", "two", "three"]
    assert accepted == ["one", "two", "three"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["recorded", "disabled", "write_failed"])
async def test_partial_final_fallback_depends_on_durable_handoff(monkeypatch, tmp_path, recovery):
    """A partial ACK alone cannot suppress normal completion if the ledger write failed."""
    from gateway import delivery_ledger as ledger

    monkeypatch.setattr(ledger, "_db_path", lambda: tmp_path / "deliveries.db")
    monkeypatch.setattr(ledger, "_PARTIAL_SENDS", {})
    monkeypatch.setattr(ledger, "ledger_enabled", lambda: recovery != "disabled")
    if recovery == "write_failed":
        def fail_write(*args):
            raise OSError("test ledger unavailable")

        monkeypatch.setattr(ledger, "mark_failed", fail_write)

    refusal = SendResult(
        success=False, error="flood_control:120.0", retry_after=120,
        raw_response={"partial_overflow": True, "delivered_chunks": 1, "total_chunks": 2},
    )

    class PartialAdapter(_DocCaptureAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            return refusal

    doc = tmp_path / "notes.pdf"
    doc.write_text("fixture", encoding="utf-8")
    final = f"one two\n\nMEDIA: {doc}"
    adapter, result = await _run_with_refused_followup(
        monkeypatch, tmp_path, _agent_returning(final), PartialAdapter,
    )
    assert not result.get("already_sent")
    assert not refusal.partial_redelivery_pending
    body = await _completion_seam(adapter, result, final)
    if recovery == "recorded":
        assert body is None
        assert adapter.documents == [str(doc)]
    else:
        assert body == final
        assert not adapter.documents
