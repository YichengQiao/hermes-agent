"""Kanban worker client self-registers its PID when the dispatcher dies before _set_worker_pid.

Regression for duplicate card execution after dispatcher SIGKILL mid-tick:
``kanban_worker_client`` replaced ``cli_single_query`` as the dispatcher's worker subprocess,
leaving a live worker with ``worker_pid IS NULL`` whenever the dispatcher died between
``_default_spawn`` and ``_set_worker_pid``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_client
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kbc.connect()
    try:
        yield conn, kb.kanban_db_path()
    finally:
        conn.close()


def _set_worker_env(monkeypatch, db_path: Path, task, *, claim_lock: str | None = None, run_id: int | None = None):
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    monkeypatch.setenv("HERMES_KANBAN_TASK", task.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id if run_id is None else run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock if claim_lock is None else claim_lock)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))


def test_worker_client_adopts_unrecorded_pid_before_owner_submit(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="unrecorded worker", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=2)
    assert claimed is not None and claimed.worker_pid is None
    _set_worker_env(monkeypatch, db_path, claimed)

    observed = {}

    async def fake_run(params, board_db):
        with kbc.connect_closing(Path(board_db)) as check_conn:
            task_row = check_conn.execute(
                "SELECT worker_pid, worker_started_at FROM tasks WHERE id = ?",
                (tid,),
            ).fetchone()
            run_row = check_conn.execute(
                "SELECT worker_pid, worker_started_at FROM task_runs WHERE id = ?",
                (claimed.current_run_id,),
            ).fetchone()
            observed["task_pid"] = task_row["worker_pid"]
            observed["task_started_at"] = task_row["worker_started_at"]
            observed["run_pid"] = run_row["worker_pid"]
            observed["run_started_at"] = run_row["worker_started_at"]
            check_conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
            check_conn.commit()
            observed["reclaimed_mid_run"] = kb.release_stale_claims(check_conn)
            observed["status_after_sweep"] = kb.get_task(check_conn, tid).status
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fake_run)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert observed["task_pid"] == os.getpid()
    assert observed["run_pid"] == os.getpid()
    assert observed["task_started_at"] and observed["run_started_at"] == observed["task_started_at"]
    assert observed["reclaimed_mid_run"] == 0
    assert observed["status_after_sweep"] == "running"
    kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert "worker_registered" in kinds
    assert "claim_extended" in kinds
    assert f"{KANBAN_WORKER_EXIT_TRAILER}0" in err


def test_worker_client_exits_without_trailer_when_run_reclaimed_before_start(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="late orphan", assignee="default")
    first = kb.claim_task(conn, tid, ttl_seconds=2)
    assert first is not None
    conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
    conn.commit()
    assert kb.release_stale_claims(conn) == 1
    second = kb.claim_task(conn, tid, ttl_seconds=60)
    assert second is not None and second.current_run_id != first.current_run_id

    _set_worker_env(monkeypatch, db_path, first)
    called = []

    async def fail_if_called(params, board_db):
        called.append((params, board_db))
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fail_if_called)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == []
    assert KANBAN_WORKER_EXIT_TRAILER not in err
    current = kb.get_task(conn, tid)
    assert current.current_run_id == second.current_run_id
    assert current.worker_pid is None


def test_worker_client_rejects_mismatched_claim_lock(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="mismatched lock", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=60)
    assert claimed is not None
    _set_worker_env(monkeypatch, db_path, claimed, claim_lock="other-host:99999")

    called = []

    async def fail_if_called(params, board_db):
        called.append(params)
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fail_if_called)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == []
    assert KANBAN_WORKER_EXIT_TRAILER not in err
    assert kb.get_task(conn, tid).worker_pid is None


def test_worker_client_skips_registration_event_when_dispatcher_already_recorded_pid(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="already recorded", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=60)
    assert claimed is not None
    kbd._set_worker_pid(conn, tid, os.getpid(), run_id=claimed.current_run_id, claim_lock=claimed.claim_lock)
    _set_worker_env(monkeypatch, db_path, claimed)

    called = []

    async def fake_run(params, board_db):
        called.append(params["task_id"])
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fake_run)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == [tid]
    assert f"{KANBAN_WORKER_EXIT_TRAILER}0" in err
    assert not [e for e in kb.list_events(conn, tid) if e.kind == "worker_registered"]


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_one_shot_quota_exit_releases_its_lane_without_another_tick(board, monkeypatch, capsys, lane):
    """A one-shot dispatcher has already gone away when its worker exits 75 (#173338)."""
    conn, db_path = board
    tid = kb.create_task(conn, title="check", assignee="default")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status=?, consecutive_failures=1 WHERE id=?", (lane, tid))
    claim = (kb.claim_review_task if lane == "review" else kb.claim_task)(conn, tid)
    _set_worker_env(monkeypatch, db_path, claim)
    monkeypatch.setattr(sys, "argv", ["kanban_worker_client", "--one-shot"])
    reset = int(time.time()) + 7200

    async def owner(params, path):
        identity = {"pid": os.getpid() + 1, "claim_lock": claim.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", identity, run_id=claim.current_run_id)
            kb._append_event(conn, tid, "worker_result", {
                **identity, "exit_code": 75, "failure_reason": "rate_limit", "failure_resets_at": reset,
            }, run_id=claim.current_run_id)
        return kanban_worker_client._exit_code({"status": "terminal"}, params, path)

    monkeypatch.setattr(kanban_worker_client, "run", owner)
    assert kanban_worker_client.main() == 75
    assert f"{KANBAN_WORKER_EXIT_TRAILER}75" in capsys.readouterr().err
    task = kb.get_task(conn, tid)
    assert (task.status, task.claim_lock, task.worker_pid, task.current_run_id) == (lane, None, None, None)
    assert task.consecutive_failures == 1
    run = conn.execute("SELECT * FROM task_runs WHERE id=?", (claim.current_run_id,)).fetchone()
    assert run["outcome"] == "rate_limited"
    assert json.loads(run["metadata"])["quota_resets_at"] == reset
    assert kbd.check_respawn_guard(conn, tid, lane=lane) == "rate_limit_cooldown"
    kbd.dispatch_once(conn, max_spawn=0)
    assert [e.kind for e in kb.list_events(conn, tid)].count("rate_limited") == 1


@pytest.mark.parametrize("case", ["replacement", "wrong_worker", "wrong_fingerprint", "regular_dispatch"])
def test_late_quota_exit_leaves_other_claims_and_regular_dispatch_to_the_sweep(board, monkeypatch, case):
    conn, db_path = board
    tid = kb.create_task(conn, title="retry", assignee="default")
    claim = kb.claim_task(conn, tid)
    _set_worker_env(monkeypatch, db_path, claim)
    argv = ["kanban_worker_client"] + ([] if case == "regular_dispatch" else ["--one-shot"])
    monkeypatch.setattr(sys, "argv", argv)

    async def owner(params, path):
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_result", {
                "pid": os.getpid() + int(case == "wrong_worker"), "claim_lock": claim.claim_lock, "exit_code": 75,
            }, run_id=claim.current_run_id)
            if case == "wrong_fingerprint":
                conn.execute("UPDATE tasks SET worker_started_at='other' WHERE id=?", (tid,))
        if case == "replacement":
            assert kb.block_task(conn, tid, reason="stop")
            assert kb.unblock_task(conn, tid)
            assert kb.claim_task(conn, tid).current_run_id != claim.current_run_id
        return kanban_worker_client._exit_code({"status": "terminal"}, params, path)

    monkeypatch.setattr(kanban_worker_client, "run", owner)
    assert kanban_worker_client.main() == 75
    assert kb.get_task(conn, tid).status == "running"
    assert "rate_limited" not in [e.kind for e in kb.list_events(conn, tid)]


@pytest.mark.parametrize("case", ["redirector", "recycled", "other_pid", "posix_parent"])
def test_one_shot_quota_exit_checks_windows_venv_launcher(board, monkeypatch, case):
    """Windows venv Popen records the redirector. Its child receives the terminal receipt."""
    conn, db_path = board
    tid = kb.create_task(conn, title="redirected worker", assignee="default")
    claim = kb.claim_task(conn, tid)
    _set_worker_env(monkeypatch, db_path, claim)
    monkeypatch.setattr(sys, "argv", ["kanban_worker_client", "--one-shot"])
    launcher = os.getpid() + 100
    monkeypatch.setattr(kb, "_IS_WINDOWS", case != "posix_parent")
    monkeypatch.setattr(os, "getppid", lambda: launcher + int(case == "other_pid"))
    monkeypatch.setattr(kbd, "_process_fingerprint", lambda pid: f"boot|{pid}")
    kbd._set_worker_pid(conn, tid, launcher, run_id=claim.current_run_id, claim_lock=claim.claim_lock)
    if case == "recycled":
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda pid: f"new|{pid}")

    async def owner(params, path):
        identity = {"pid": launcher + 2, "claim_lock": claim.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", identity, run_id=claim.current_run_id)
            kb._append_event(conn, tid, "worker_result", {**identity, "exit_code": 75}, run_id=claim.current_run_id)
        return kanban_worker_client._exit_code({"status": "terminal"}, params, path)

    monkeypatch.setattr(kanban_worker_client, "run", owner)
    assert kanban_worker_client.main() == 75
    assert kb.get_task(conn, tid).status == ("ready" if case == "redirector" else "running")
