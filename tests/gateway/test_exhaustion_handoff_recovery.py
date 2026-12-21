"""An exhaustion reset interrupted at any durable boundary keeps the accepted FIFO (#171418)."""
import asyncio
import json
import os
import subprocess
import sys

import pytest

from gateway.run_runtime import recover_profile_native_sessions
from gateway.session import SessionStore
from gateway.session_automation import reset_and_rehome_messages
from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.test_native_fifo_context_exhaustion import _admit, _native_gateway


async def _interrupt_reset(boundary, held):
    patch = pytest.MonkeyPatch()
    if boundary == "recovery":
        # Interrupt startup after the move commits but before it retires the marker.
        patch.setattr(SessionStore, "clear_pending_rehome", lambda self, entry: os._exit(72))
    async with _native_gateway(patch, TelegramAdapter) as native:
        assert boundary != "recovery", "startup did not finish the pending move"
        runner, authority = native.runner, native.authority
        a, b, c = [(await _admit(native, text))[1] for text in "ABC"]

        def crash(*args, **kwargs):
            (get_hermes_home() / "before.json").write_text(json.dumps(
                [a.ref.session_id, b.admission_id, c.admission_id]))
            os._exit(71)  # no graceful shutdown or finally blocks

        async def exhaust(event, source, session_key, run_generation):
            assert event.text == "A"
            if held:
                await authority.persistence.aio.admissions.hold_queue(
                    epoch=authority.epoch, session_id=a.ref.session_id, request_ids=["B", "C"])
            entry = runner.session_store.lookup_by_session_key(session_key)
            result = {"failed": True, "compression_exhausted": True, "messages": []}
            execution_result.get()["result"] = result
            await runner._hmwa_compression_exhaustion_reset(result, "context exhausted", entry, session_key, source)

        target = authority.persistence.admissions if boundary == "rehome_queued" else runner.session_store
        patch.setattr(target, boundary, crash)
        patch.setattr(runner, "_handle_message_with_agent", exhaust)
        await authority._drain(a.ref)
        raise AssertionError("did not reach the interrupted write")


async def _crash_child(home, boundary, expected, *, held=False):
    proc = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c",
                         f"import asyncio; from {__name__} import _interrupt_reset; "
                         f"asyncio.run(_interrupt_reset({boundary!r}, {held!r}))"],
        env=dict(os.environ, HERMES_HOME=str(home)), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=90, check=False)
    assert proc.returncode == expected, proc.stdout + proc.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize(("boundary", "held"), [
    ("finish_session_reset", False),
    ("rehome_queued", False),
    ("clear_pending_rehome", False),
    pytest.param("rehome_queued", True, id="held-across-two-crashes"),
])
async def test_restart_finishes_only_the_pending_queue_move(monkeypatch, boundary, held):
    home = get_hermes_home()
    await _crash_child(home, boundary, 71, held=held)
    if held:
        await _crash_child(home, "recovery", 72)
    old, b, c = json.loads((home / "before.json").read_text())
    async with _native_gateway(monkeypatch, TelegramAdapter) as native:
        authority = native.authority
        admissions = authority.persistence.admissions
        ran = []

        async def turn(event, source, session_key, run_generation):
            ran.append(event.text)
            execution_result.get()["result"] = {"final_response": "reply", "messages": []}
            return "reply"

        monkeypatch.setattr(native.runner, "_handle_message_with_agent", turn)
        await recover_profile_native_sessions(native.runner, authority)
        if held:
            target = admissions.get(admission_id=b).target_session_id
            assert (await _admit(native, "B"))[1].admission_id == b
            assert admissions.queue_hold(session_id=target) == {"B", "C"}
            await authority._drain(SessionRef(authority.profile_id, target))
            assert ran == [], "restart released the user's Stop"
            conn = AuthorityConnection(authority, object(), {"user_id": "human"})
            reply = await conn.dispatch({"id": 1, "method": "prompt.resume_queue", "params": {"session_id": target}})
            assert "error" not in reply, reply
            assert not admissions.queue_hold(session_id=target)
        (_, later), (_, retry) = await asyncio.gather(_admit(native, "D"), _admit(native, "B"))
        assert later.ref.session_id != old
        assert retry.admission_id == b
        assert [r.admission_id for r in admissions.list(session_id=later.ref.session_id)] == [b, c, later.admission_id]
        if old in authority.sessions:
            await authority._drain(SessionRef(authority.profile_id, old))
        await authority._drain(later.ref)
        assert ran == list("BCD")
        assert [r.request_id for r in admissions.list(session_id=old, pending_only=False)] == ["A"]
        assert not native.runner.session_store.pending_rehomes()


@pytest.mark.asyncio
async def test_failed_move_fences_both_queues_until_restart(monkeypatch):
    async with _native_gateway(monkeypatch) as native:
        runner, authority = native.runner, native.authority
        admissions = authority.persistence.admissions
        _, original = await _admit(native, "B")
        key = runner._session_key_for_source(native.source)

        def unavailable(**kwargs):
            raise OSError("interrupted move")

        monkeypatch.setattr(admissions, "rehome_queued", unavailable)
        with pytest.raises(OSError, match="interrupted move"):
            await reset_and_rehome_messages(runner, key, original.ref.session_id)
        await authority._drain(original.ref)
        with pytest.raises(AuthorityRefusal) as refusal:
            await _admit(native, "D")
        assert refusal.value.reason == "storage_unavailable"
        assert admissions.get(admission_id=original.admission_id).status == "queued"
        replacement = runner.session_store.lookup_by_session_key(key)
        assert admissions.list(session_id=replacement.session_id) == []


@pytest.mark.asyncio
async def test_ordinary_reset_does_not_transfer_a_previous_queue(monkeypatch):
    async with _native_gateway(monkeypatch) as native:
        _, original = await _admit(native, "B")
        key = native.runner._session_key_for_source(native.source)
        replacement = await native.runner.async_session_store.reset_session(key)
    async with _native_gateway(monkeypatch) as restarted:
        admissions = restarted.authority.persistence.admissions
        assert admissions.list(session_id=replacement.session_id) == []
        assert admissions.get(admission_id=original.admission_id).target_session_id == original.ref.session_id
