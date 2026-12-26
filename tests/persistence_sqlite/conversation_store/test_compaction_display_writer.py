"""A long history must not hold the writer while rebuilding display keys (#173523)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from persistence.sqlite.conversation._store import display_reconcile, messages as m, uid_carry
from persistence.sqlite.conversation._store.sessions import create_session, get_session


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


def _seed(db, archived=True):
    create_session(db, "s", source="desktop")
    m.append_messages_batch(db, "s", [
        dict(role="assistant", content=f"reply {i}", timestamp=1700000000.0 + i)
        for i in range(1020)])
    ids = [r[0] for r in db._read_all("SELECT id FROM messages WHERE session_id = 's' ORDER BY id")]
    if archived:
        db._execute_write(lambda c: c.execute(
            "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 's' AND id <= ?", (ids[-11],)))
    return ids


@pytest.mark.requires_wal
@pytest.mark.parametrize(("named", "archived"), [(False, True), (True, True), (False, False)])
def test_lease_and_concurrent_append_can_commit_during_display_work(store, monkeypatch, named, archived):
    db = store.holder()
    ids = _seed(db, archived)
    create_session(db, "other", source="desktop")
    lease = dict(session_id="other", holder="observer")
    assert store.coordination.try_acquire_turn_lease(**lease)
    started, resume = Event(), Event()
    original = m._display_dedupe_key
    visited = []

    def pause(holder, row):
        if row["content"] == "reply 0":
            visited.append(row["id"])
            started.set()
            assert resume.wait(30)
        return original(holder, row)

    monkeypatch.setattr(m, "_display_dedupe_key", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        commit = pool.submit(m.archive_and_compact, db, "s", [
            dict(role="assistant", content="summary", _compressed_summary=True)],
            watermark=ids[-1], covered_ids=ids[-10:] if named else None, system_prompt="updated")
        try:
            assert started.wait(20)
            assert store.coordination.refresh_turn_lease(**lease, patience_s=3)
            assert store.coordination.sweep_orphaned_completions(now=1700002000.0, dead_owners=frozenset()) == ()
            m.append_message(db, "s", "user", "late")
            # Display hashing may take seconds. Its read snapshot must not pin the
            # lease refresh and append in the WAL until the entire history is hashed.
            with db._lock:
                busy, frames, copied = db._conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            assert busy == 0 and frames > 0 and copied == frames
        finally:
            resume.set()
        assert commit.result(timeout=20) == 2
    assert visited == [ids[0]]
    assert get_session(db, "s")["system_prompt"] == "updated"
    assert [r["content"] for r in m.get_messages(db, "s")] == ["summary", "late"]


@pytest.mark.requires_wal
def test_large_payload_does_not_end_the_scan_or_extend_it_to_concurrent_appends(store, monkeypatch):
    db = store.holder()
    ids = _seed(db)
    db._execute_write(lambda c: c.execute(
        "UPDATE messages SET content = ? WHERE id = ?", ("x" * 600_000, ids[0])))
    original = display_reconcile._keys
    seen = []

    def append_during_scan(holder, row):
        seen.append(row["id"])
        if row["id"] == ids[0]:
            m.append_message(db, "s", "user", "later")
        return original(holder, row)

    monkeypatch.setattr(display_reconcile, "_keys", append_during_scan)
    assert m.prepare_display_keys(db, "s") is not None
    assert seen == ids
    assert m.get_messages(db, "s")[-1]["content"] == "later"


@pytest.mark.requires_wal
@pytest.mark.parametrize("assignment", ["content = 'edited'", "timestamp = timestamp + 10"])
def test_writer_does_not_apply_a_key_prepared_before_an_edit(store, monkeypatch, assignment):
    db = store.holder()
    rid = _seed(db)[0]
    prepare = m.prepare_display_keys

    def race(holder, sid):
        prepared = prepare(holder, sid)
        assert prepared
        db._execute_write(lambda c: c.execute(f"UPDATE messages SET {assignment} WHERE id = ?", (rid,)))
        return prepared

    monkeypatch.setattr(m, "prepare_display_keys", race)
    m.archive_and_compact(db, "s", [dict(role="user", content="summary")])
    row = db._read_one("SELECT * FROM messages WHERE id = ?", (rid,))
    assert row["display_identity"] == m._display_identity(m._display_dedupe_key(db, row))


def test_no_pooled_reader_still_repairs_a_split_generation(store, monkeypatch):
    db = store.holder()
    rid = _seed(db)[0]
    db._execute_write(lambda c: c.execute("UPDATE messages SET display_identity = zeroblob(32) WHERE id = ?", (rid,)))
    monkeypatch.setattr(db, "_checkout_read_conn", lambda: None)
    m.archive_and_compact(db, "s", [dict(role="user", content="summary")])
    row = db._read_one("SELECT * FROM messages WHERE id = ?", (rid,))
    assert row["display_identity"] == m._display_identity(m._display_dedupe_key(db, row))


def test_uid_carry_keeps_an_older_forward_link_without_scanning_archived_bodies(store):
    db = store.holder()
    create_session(db, "s", source="desktop")
    original = m.append_message(db, "s", "user", "question", timestamp=1700000000.0)
    m.archive_and_compact(db, "s", [dict(role="user", content="question", timestamp=1700000000.0)])
    carried = m.get_messages_as_conversation(db, "s", include_row_ids=True)
    assert carried[0]["message_uid"]
    m.archive_and_compact(db, "s", carried, tail_count=1)
    with db._read_ctx() as conn:
        assert uid_carry.snapshot_display_links(conn, "s") == {
            carried[0]["_row_id"]: (carried[0]["message_uid"], [original])}
        plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + uid_carry._DISPLAY_LINKS, ("s",))]
        assert any("idx_messages_display_page" in step for step in plan), plan


@pytest.mark.requires_wal
def test_writer_reads_history_in_batches_without_losing_subsecond_times(store, monkeypatch):
    db = store.holder()
    ids = _seed(db)
    # A rounded timestamp would change the identity or force another payload read per row.
    db._execute_write(lambda c: c.execute(
        "UPDATE messages SET timestamp = timestamp + 0.1234567 WHERE session_id = 's'"))
    before = db._conn.row_factory
    fetched = 0

    def count(cursor, row):
        nonlocal fetched
        fetched += 1
        return before(cursor, row)

    monkeypatch.setattr(db._conn, "row_factory", count)
    m.archive_and_compact(db, "s", [dict(role="assistant", content="summary")],
                          watermark=ids[-1], system_prompt="After compaction")
    assert fetched < len(ids) // 2
    assert get_session(db, "s")["system_prompt"] == "After compaction"
    rows = db._read_all("SELECT * FROM messages WHERE session_id = 's' ORDER BY id")
    assert len(rows) == len(ids) + 1
    for row in rows:
        assert row["display_identity"] == m._display_identity(m._display_dedupe_key(db, row))


@pytest.mark.requires_wal
def test_legacy_blob_metadata_falls_back_without_losing_the_next_page(store):
    db = store.holder()
    ids = _seed(db)
    db._execute_write(lambda c: c.execute(
        "UPDATE messages SET absorbed_message_uids = ?, display_identity = NULL WHERE id IN (?, ?)",
        (b'["older"]', ids[0], ids[-1])))
    m.archive_and_compact(db, "s", [dict(role="assistant", content="summary")])
    for rid in (ids[0], ids[-1]):
        row = db._read_one("SELECT * FROM messages WHERE id = ?", (rid,))
        assert row["display_identity"] == m._display_identity(m._display_dedupe_key(db, row))
