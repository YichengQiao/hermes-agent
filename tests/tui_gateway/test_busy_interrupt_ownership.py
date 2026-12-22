"""An interrupt queued for a busy prompt must not follow the agent into its next turn (#173616)."""

import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


@pytest.fixture
def busy(monkeypatch):
    workers, calls = [], []
    session = {"running": True, "history_lock": threading.Lock(), "history": [], "attached_images": []}
    server._start_inflight_turn(session, "first")

    def interrupt():
        calls.append((session["inflight_turn"]["user"], session["history_lock"].locked()))

    session["agent"] = SimpleNamespace(interrupt=interrupt)
    monkeypatch.setattr(server, "_load_busy_input_mode", lambda: "interrupt")
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda s: False)
    monkeypatch.setattr(server, "_persist_queued_user_row", lambda *a: None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda s: False)
    monkeypatch.setattr(server, "_notif_take_for_turn", lambda *a, **kw: (None, None))

    def defer(*, target, **kwargs):
        return SimpleNamespace(start=lambda: workers.append(target))

    monkeypatch.setattr(server, "threading", SimpleNamespace(Thread=defer))
    return session, workers, calls


def _submit(session, text):
    result = server._handle_busy_submit("r", "sid", session, text, None)
    assert result["result"]["status"] == "queued"


def test_worker_runs_after_the_followup_has_already_drained(busy, monkeypatch):
    session, workers, calls = busy
    _submit(session, "next")
    session["running"] = False
    server._clear_inflight_turn(session)
    dispatched = []

    def run(rid, sid, current, text, **kwargs):
        server._start_inflight_turn(current, text)
        dispatched.append(text)
        workers.pop()()
        return True

    monkeypatch.setattr(server, "_run_prompt_submit", run)
    assert server._drain_queued_prompt("r", "sid", session)
    assert dispatched == ["next"]
    assert calls == []


def test_compute_host_interrupt_does_not_follow_a_reused_session_id(busy, monkeypatch):
    session, workers, calls = busy
    session["agent"] = None
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda s: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: SimpleNamespace(interrupt=calls.append))
    _submit(session, "next")
    server._start_inflight_turn(session, "first")  # even identical prompts have different owners
    workers.pop()()
    assert calls == []


def test_rejected_redirect_cannot_interrupt_a_turn_that_started_during_redirect(busy):
    session, workers, calls = busy

    def reject(text):
        server._start_inflight_turn(session, "replacement")
        return False

    session["agent"]._supports_active_turn_redirect = True
    session["agent"].redirect = reject
    _submit(session, "next")
    for worker in workers:
        worker()
    assert session["queued_prompt"]["text"] == "next"
    assert calls == []


def test_new_claim_can_request_its_own_interrupt_while_one_worker_is_pending(busy):
    session, workers, calls = busy
    _submit(session, "next")
    session["running"] = False
    assert server._notif_claim_turn(session)
    server._start_inflight_turn(session, "second")
    _submit(session, "change")
    _submit(session, "another change")
    assert len(workers) == 1
    workers.pop()()
    assert calls == [("second", False)]


def test_claim_changes_before_either_turn_has_an_inflight_row(busy):
    session, workers, calls = busy
    session["running"] = False
    server._clear_inflight_turn(session)
    session["agent"].interrupt = lambda: calls.append("stop")
    assert server._notif_claim_turn(session)
    _submit(session, "next")
    server._notif_release_turn(session)
    assert server._notif_claim_turn(session)
    workers.pop()()
    assert calls == []


def test_a_blocking_interrupt_does_not_swallow_the_next_turn_request(busy):
    session, workers, calls = busy

    def stop():
        calls.append(session["inflight_turn"]["user"])
        if len(calls) == 1:
            server._start_inflight_turn(session, "second")
            _submit(session, "change the second turn")

    session["agent"].interrupt = stop
    _submit(session, "next")
    workers.pop()()
    assert calls == ["first", "second"]
    assert not workers
