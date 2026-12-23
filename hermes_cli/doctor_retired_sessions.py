"""Find local delivery targets left behind after session retirement."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from hermes_cli.doctor_report import Finding, check_ok, check_warn, warn_on_error
from persistence import SessionId
from persistence_assembly import open_persistence_reader, profile_scope


def _cron_origins(home: Path) -> Counter[str]:
    if not (home / "cron" / "jobs.json").is_file():
        return Counter()
    # Normal job loading can repair and rewrite the file during a diagnostic.
    from cron.job_args import _normalize_deliver_param
    from cron.jobs import _peek_jobs_unlocked, use_cron_store

    with use_cron_store(home):
        jobs = _peek_jobs_unlocked()
    if jobs is None:
        check_warn("Could not check cron origins for retired sessions")
    counts: Counter[str] = Counter()
    for job in jobs or ():
        origin = job.get("origin") if isinstance(job, dict) else None
        if not isinstance(origin, dict) or origin.get("platform") != "local":
            continue
        # Editing --deliver leaves origin metadata intact. Count only routes still using it.
        lanes = (_normalize_deliver_param(job.get(field)) or "" for field in ("deliver", "failure_deliver"))
        if isinstance(origin.get("chat_id"), str) and any(
            part.strip() == "origin" for lane in lanes for part in lane.split(",")
        ):
            counts[origin["chat_id"]] += 1
    return counts


class _SessionTargets(NamedTuple):
    retired: set[str]
    missing: set[str]
    loops: set[str]
    active: set[str]


def _classify(path: Path, targets: set[str]) -> _SessionTargets:
    from hermes_cli.loops import _parse_state

    retired, missing, loops, active = set(), set(), set(), set()
    with open_persistence_reader(path, patience_s=0.25, record_init_error=False) as store:
        for entry in store.state_meta.list_prefix("loop:"):
            sid = entry.key.removeprefix("loop:")
            loops.add(sid)
            state = _parse_state(entry.value)
            if state and state.status == "active":
                active.add(sid)
        # A cleared loop is audit history. Only active loops are targets on their own.
        for sid in targets | active:
            key = SessionId(sid)
            fenced = store.runtime.retired_session(sid)
            if not fenced and sid not in loops:
                continue
            if store.sessions.get(key) is not None:
                continue
            marks = store.bindings.binding_marks(key)
            if not marks.policy and not marks.legacy:
                (retired if fenced else missing).add(sid)
    return _SessionTargets(retired, missing, loops, active)


def check_retired_sessions(f: Finding, should_fix: bool, home: Path, path: Path) -> None:
    from hermes_cli import kanban_db as kb, kanban_db_notify as notify

    profile = profile_scope(home=home).name
    boards = {kb.kanban_db_path(board=b["slug"]).resolve() for b in kb.list_boards(include_archived=False)}
    subs: dict[Path, dict[str, int]] = {}
    for board in boards:
        with warn_on_error("Could not check a Kanban board for retired sessions", ""):
            subs[board] = notify.local_notify_counts(board, profile)
    jobs = _cron_origins(home)
    targets = set(jobs).union(*subs.values())
    retired, missing, loops, active = _classify(path, targets)
    if missing:
        msg = (f"{len(missing)} missing session(s) with loop records still referenced by "
               f"{sum(counts.get(sid, 0) for counts in subs.values() for sid in missing)} Kanban "
               f"subscription(s), {sum(jobs[sid] for sid in missing)} cron origin(s), "
               f"{len(missing & active)} active loop(s)")
        check_warn(msg, "Retirement unconfirmed. Review the targets manually.")
        f.manual_issues.append(msg)
    if not retired:
        return

    stale = {}
    for board, counts in subs.items():
        if matches := retired.intersection(counts):
            stale[board] = {sid: counts[sid] for sid in matches}
    total = sum(sum(counts.values()) for counts in stale.values())
    origins = sum(jobs[sid] for sid in retired)
    check_warn(f"{len(retired)} retired local session(s) still referenced",
               f"{total} Kanban subscription(s), {origins} cron origin(s), "
               f"{len(retired & loops)} loop record(s) ({len(retired & active)} active)")
    if origins:
        f.manual_issues.append("Review retired cron origins with hermes cron list and choose a new "
                               "delivery target with hermes cron edit <id> --deliver <target> or --failure-deliver")
    if retired & active:
        f.manual_issues.append("Review active loops targeting retired sessions")
    if total:
        _offer_cleanup(f, should_fix, path, profile, stale, total)


def _offer_cleanup(f: Finding, should_fix: bool, path: Path, profile: str,
                   stale: dict[Path, dict[str, int]], total: int) -> None:
    from hermes_cli import kanban_db_notify as notify
    from hermes_cli.cli_output import prompt_yes_no

    question = f"Remove {total} Kanban subscription(s) targeting retired local sessions in this profile?"
    if not (should_fix and sys.stdin and sys.stdin.isatty() and prompt_yes_no(question, default=False)):
        f.issues.append("Run hermes doctor --fix interactively to remove retired Kanban subscriptions")
        return
    # The prompt may have stayed open across a store restore.
    targets = {sid for counts in stale.values() for sid in counts}
    if not targets <= _classify(path, targets).retired:
        f.issues.append("Retirement status changed. Run hermes doctor again.")
        return
    removed = 0
    for board, counts in stale.items():
        with warn_on_error("Could not clean a Kanban board. Re-run doctor to check its subscriptions.", ""):
            removed += notify.remove_local_notify_subs(board, profile, counts)
    if removed:
        check_ok(f"Removed {removed} retired Kanban subscription(s)")
        f.fixed += 1
    if removed < total:
        f.issues.append("Recheck remaining Kanban subscriptions with hermes doctor")
