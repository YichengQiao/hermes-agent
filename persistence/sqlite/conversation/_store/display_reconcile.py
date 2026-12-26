"""Prepare expensive display keys on a pooled reader before a compaction takes the writer."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

from session_rules.turns import STEER_DISPLAY_KIND

_PAYLOAD = "role, content, tool_call_id, tool_calls, tool_name, api_content, display_metadata"
_FIELDS = ("id, timestamp, display_kind, display_order, display_identity, message_uid, "
           "absorbed_message_uids, _compressed_summary, active, compacted")
_SCAN = (" FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? AND id > ? "
         f"AND (active = 1 OR compacted = 1 OR display_kind = '{STEER_DISPLAY_KIND}')")
_FULL = f"SELECT {_FIELDS}, {_PAYLOAD}"
_REVISION = "SELECT transcript_revision FROM sessions WHERE id = ?"
_PAGE = _FULL + _SCAN + " AND id <= ? ORDER BY id LIMIT 128"


def _stamp(row):
    # The transcript and display revision triggers cover every payload input, including
    # steer sidecars and handoff metadata. These fields can change without a revision bump.
    return row["timestamp"], row["message_uid"], row["_compressed_summary"], row["absorbed_message_uids"]


def _keys(holder, row):
    from .messages import _display_dedupe_key, _display_identity, _restated_uids

    return _display_identity(_display_dedupe_key(holder, row)), _restated_uids(row)


def _page(conn, sid, after, through):
    """End the read snapshot before hashing. Bound large payloads as well as the row count."""
    batch, remaining = [], 512 * 1024
    with closing(conn.execute(_PAGE, (sid, after, through))) as rows:
        for row in rows:
            batch.append(row)
            for field in ("content", "tool_calls", "api_content", "display_metadata"):
                remaining -= len(row[field] or "")
            if remaining <= 0:
                break
    return batch


def prepare_display_keys(holder, sid):
    """Keep only fixed-size identities and restatement references, never message bodies.

    Append-only traffic and unrelated ledger writes need not invalidate this work. A changed
    transcript discards the whole preparation. Slots and visibility are always read at commit.
    """
    # Keep small transcripts on the single-pass path. The size probe uses the session index.
    try:
        with holder._read_ctx(pooled_only=True) as conn:
            if conn is None or not conn.execute(
                    "SELECT 1 FROM messages WHERE session_id = ? LIMIT 1 OFFSET 500", (sid,)).fetchone():
                return None
            # A fixed upper bound prevents the scan chasing a stream of concurrent appends.
            start = conn.execute(
                "SELECT transcript_revision, (SELECT max(id) FROM messages WHERE session_id = sessions.id) "
                "FROM sessions WHERE id = ?", (sid,)).fetchone()
            if start is None or start[1] is None:
                return None
            revision, through = start
            after, keys = 0, {}
            while after < through:
                batch = _page(conn, sid, after, through)
                if not batch:
                    break
                keys.update((r["id"], (_stamp(r), _keys(holder, r))) for r in batch)
                after = batch[-1]["id"]
            return revision, keys
    except sqlite3.Error:
        # This speculative read may lose its WAL snapshot. The writer still has the full path.
        return None


# sqlite3_step releases the GIL for each result row. Return a page of writer-side
# metadata in one step, keeping message bodies and their hashing off this path.
# SQLite's default JSON formatting can round a subsecond timestamp. Keep enough
# digits to round-trip a REAL before comparing it with the reader's stamp.
_METADATA = ("id", "timestamp", "display_order", "display_identity", "message_uid",
             "absorbed_message_uids", "_compressed_summary", "active", "compacted")
_META_PAGE = f"SELECT {_FIELDS}" + _SCAN + " ORDER BY id LIMIT 256"
_PACKED = (
    "SELECT json_group_array(json_array(id, "
    "CASE WHEN typeof(timestamp)='real' THEN printf('%!.26g', timestamp) END, display_order, "
    "CASE WHEN typeof(display_identity)='blob' THEN hex(display_identity) END, "
    "message_uid, absorbed_message_uids, _compressed_summary, active, compacted)) "
    f"FROM ({_META_PAGE})"
)


def _metadata_page(conn, params):
    try:
        packed = conn.execute(_PACKED, params).fetchone()[0]
    except sqlite3.OperationalError:
        # Legacy BLOBs in text columns cannot be encoded by json_array.
        with closing(conn.execute(_META_PAGE, params)) as rows:
            yield from rows
        return
    for values in json.loads(packed):
        row = dict(zip(_METADATA, values))
        if row["timestamp"] is not None:
            row["timestamp"] = float(row["timestamp"])
        if row["display_identity"] is not None:
            row["display_identity"] = bytes.fromhex(row["display_identity"])
        yield row


def reconciliation_scan(holder, conn, sid, prepared):
    """Return a page reader and its key lookup. A missed row always uses the writer's payload."""
    keys = {}
    if prepared is not None:
        revision = conn.execute(_REVISION, (sid,)).fetchone()
        if revision and revision[0] == prepared[0]:
            keys = prepared[1]

    def lookup(row):
        if keys:
            saved = keys.get(row["id"])
            if saved and saved[0] == _stamp(row):
                return saved[1]
            row = conn.execute(_FULL + " FROM messages WHERE id = ?", (row["id"],)).fetchone()
        return _keys(holder, row)

    def rows_after(last_id):
        if keys:
            yield from _metadata_page(conn, (sid, last_id))
        else:
            with closing(conn.execute(_FULL + _SCAN + " ORDER BY id LIMIT 1000", (sid, last_id))) as rows:
                yield from rows

    return rows_after, lookup
