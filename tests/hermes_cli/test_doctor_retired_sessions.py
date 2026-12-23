"""Doctor should distinguish stale delivery routes from retained audit history."""

import json
from pathlib import Path

import pytest

from hermes_cli import doctor, doctor_state, kanban_db as kb, kanban_db_notify as notify
from hermes_cli.kanban_db_connect import connect_closing
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from session_rules.automation import LoopState


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(doctor, "HERMES_HOME", root)
    for name in ("_state_db_health", "_state_db_stats", "_state_db_wal"):
        monkeypatch.setattr(doctor_state, name, lambda *args: None)
    monkeypatch.setattr(doctor_state, "_retired_wal_holders", lambda *args: False)
    store = open_persistence(profile_scope(home=root))
    try:
        for sid in ("removed", "live"):
            store.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
        store.sessions.delete(SessionId("removed"), media_root=root / "media")
        assert store.runtime.retired_session("removed")
        for sid in ("removed", "unknown", "live"):
            store.state_meta.set(f"loop:{sid}", LoopState(prompt="private", status="cleared").to_json())
    finally:
        store.close()
    return root


def subscribe(conn, chat="removed", profile="default", platform="local"):
    task = kb.create_task(conn, title="private")
    notify.add_notify_sub(conn, task_id=task, platform=platform, chat_id=chat,
                          notifier_profile=profile, delivery_mode="notify+wake")


def test_audit_history_alone_is_quiet(home, capsys):
    result = doctor_state._check_state_db(True)
    assert not result.issues and not result.manual_issues
    assert not kb.kanban_db_path().exists()
    assert not (home / "cron" / "jobs.json").exists()
    assert "retired" not in capsys.readouterr().out


def test_reports_counts_across_boards_and_preserves_cron(home, monkeypatch, capsys):
    kb.create_board("extra")
    with connect_closing(board="extra") as conn:
        subscribe(conn)
    with connect_closing() as conn:
        for _ in range(24):
            subscribe(conn)
        subscribe(conn, platform="telegram")
        subscribe(conn, profile="other")
        subscribe(conn, profile=None)
        subscribe(conn, chat="live")
        subscribe(conn, chat="unknown")
    jobs = home / "cron" / "jobs.json"
    jobs.parent.mkdir(exist_ok=True)
    original = json.dumps({"jobs": [{"deliver": "origin", "origin": {"platform": p, "chat_id": "removed"}}
                                    for p in ("local", "telegram")]})
    jobs.write_text(original, encoding="utf-8")
    result = doctor_state._check_state_db(False)
    out = capsys.readouterr().out
    assert "25 Kanban" in out and "1 cron" in out and "1 loop" in out
    assert "private" not in out and "removed" not in out
    assert any("cron edit" in issue for issue in result.manual_issues)
    assert notify.count_notify_subs() == 29

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda _: "n")
    assert not doctor_state._check_state_db(True).fixed
    assert notify.count_notify_subs() == 29
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda _: "yes")
    assert doctor_state._check_state_db(True).fixed
    assert notify.count_notify_subs() == 5
    assert notify.count_notify_subs(board="extra") == 0
    assert jobs.read_text(encoding="utf-8") == original
    assert not doctor_state._check_state_db(True).fixed


def test_missing_session_without_retirement_is_manual_only(home, monkeypatch):
    with connect_closing() as conn:
        subscribe(conn, chat="unknown")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda _: pytest.fail("no confirmed retirement"))
    result = doctor_state._check_state_db(True)
    assert result.manual_issues and not result.fixed
    assert notify.count_notify_subs() == 1


def test_noninteractive_fix_and_concurrent_changes_are_safe(home, monkeypatch):
    with connect_closing() as conn:
        subscribe(conn)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda _: pytest.fail("not a tty"))
    assert doctor_state._check_state_db(True).issues
    assert notify.count_notify_subs() == 1

    def subscribe_during_prompt(_):
        with connect_closing() as conn:
            subscribe(conn)
        return "yes"

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("hermes_cli.cli_output.line_input", subscribe_during_prompt)
    result = doctor_state._check_state_db(True)
    assert result.issues and not result.fixed
    assert notify.count_notify_subs() == 2


def test_retired_target_needs_no_loop_and_pinned_board_counts_once(home, monkeypatch, capsys):
    store = open_persistence(profile_scope(home=home))
    try:
        sid = SessionId("no-loop")
        store.sessions.create(NewSession(session_id=sid, source="local"))
        store.sessions.delete(sid, media_root=home / "media")
    finally:
        store.close()
    kb.create_board("extra")
    with connect_closing() as conn:
        subscribe(conn, chat="no-loop")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    assert doctor_state._check_state_db(False).issues
    out = capsys.readouterr().out
    assert "1 Kanban" in out and "0 loop" in out


def test_only_active_loop_is_a_target_on_its_own(home, capsys):
    store = open_persistence(profile_scope(home=home))
    try:
        store.state_meta.set("loop:removed", LoopState(prompt="private").to_json())
    finally:
        store.close()
    assert doctor_state._check_state_db(False).manual_issues
    assert "1 active" in capsys.readouterr().out


def test_bad_board_does_not_hide_cron_or_rewrite_jobs(home, capsys):
    kb.kanban_db_path().write_bytes(b"bad board")
    jobs = home / "cron" / "jobs.json"
    jobs.parent.mkdir(exist_ok=True)
    origin = {"platform": "local", "chat_id": "removed"}
    original = json.dumps({"jobs": [
        {"origin": origin, "deliver": "local"},
        {"origin": origin, "deliver": "telegram", "failure_deliver": ["telegram", "origin"]},
        {"origin": "legacy", "deliver": "origin"},
    ]})
    jobs.write_text(original, encoding="utf-8")
    result = doctor_state._check_state_db(True)
    out = capsys.readouterr().out
    assert "Could not check a Kanban board" in out and "1 cron" in out
    assert result.manual_issues and not result.fixed
    assert jobs.read_text(encoding="utf-8") == original
    assert kb.kanban_db_path().read_bytes() == b"bad board"
