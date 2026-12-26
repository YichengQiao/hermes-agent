"""The SQLite listing preview trims leading whitespace before the head cut, so every cut preview carries the ``...``
marker and the shaped text is the first 60 characters of the message's text."""

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, RecentBrowseQuery
from persistence.sqlite import SQLiteBackend
from session_rules.turns import (
    SUMMARY_PREFIX, _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER,
)
from tests.persistence_sqlite.conftest import store_for

KEY = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"


@pytest.mark.parametrize("lead", ["", "\n\n\t  ", " " * 20])
def test_recent_preview_cuts_after_the_leading_whitespace(backend, scope_a, lead):
    store = backend.open(scope_a)
    text = f"{'x' * 24} {KEY} is the key"
    store.sessions.create(NewSession("s_cut", "cli"))
    store.messages.append("s_cut", NewMessage(role="user", content=lead + text))
    store.sessions.create(NewSession("s_dots", "cli"))
    store.messages.append("s_dots", NewMessage(role="user", content="wait..."))

    previews = {entry.session_id: entry.preview
                for entry in store.sessions.list_recent_sessions(RecentBrowseQuery(limit=10))}

    assert previews["s_cut"] == text[:60] + "..."
    assert previews["s_dots"] == "wait..."


@pytest.mark.parametrize("layout", ["standalone", "leading", "merged"])
def test_preview_ignores_markers_in_fenced_transcript_examples(backend, scope_a, layout):
    """The index scan must skip a pure handoff but keep a live request on either side."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession("transcript", "cli"))
    ask = "Did the migration tests pass?"
    quote = f"```log\n{_SUMMARY_END_MARKER}\n```"
    summary = f"{SUMMARY_PREFIX}\n## State\n{quote}\nPending work.\n\n{_SUMMARY_END_MARKER}"
    prior = f"{ask}\n~~~\n{_MERGED_SUMMARY_DELIMITER}\n~~~"
    rows = {
        "standalone": [summary, ask],
        "leading": [summary + "\n\n" + ask],
        "merged": [f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{prior}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{summary}"],
    }[layout]
    for text in rows:
        store.messages.append("transcript", NewMessage(role="user", content=text))

    expected = prior.replace("\n", " ")[:60] + "..." if layout == "merged" else ask
    reader = SQLiteBackend({scope_a.hermes_home_key: store_for(scope_a)}, read_only=True)
    try:
        for sessions in (store.sessions, reader.open(scope_a).sessions):
            recent = sessions.list_recent_sessions(RecentBrowseQuery(limit=1))
            assert recent[0].preview == expected
            assert sessions.previews_for(["transcript"]) == {"transcript": expected}
    finally:
        reader.close()
