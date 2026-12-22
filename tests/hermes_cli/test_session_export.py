import json
import sys

import hermes_cli.main as main_mod
from hermes_cli.session_export import export_record_count, render_sessions_export
from hermes_cli.session_export_html import (
    _generate_messages_html,
    generate_multi_session_html_export,
)
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import STEER_MARKER_CLOSE, STEER_MARKER_OPEN, SUMMARY_PREFIX, _SUMMARY_END_MARKER
from tests.fixtures.storage_seed import seed_messages, seed_session


def _sample_session():
    return {
        "id": "sess-123",
        "source": "cli",
        "model": "test/model",
        "title": "Debug auth flow",
        "started_at": 1700000000,
        "message_count": 5,
        "messages": [
            {
                "id": 1,
                "role": "system",
                "content": "hidden system context",
                "timestamp": 1700000000,
            },
            {
                "id": 2,
                "role": "user",
                "content": "Why is login broken?",
                "timestamp": 1700000001,
                "platform_message_id": "evt-2",
            },
            {
                "id": 3,
                "role": "assistant",
                "content": "I will inspect the auth middleware.",
                "timestamp": 1700000002,
            },
            {
                "id": 4,
                "role": "tool",
                "tool_name": "read_file",
                "content": "def redirect_after_login(): pass",
                "timestamp": 1700000003,
            },
            {
                "id": 5,
                "role": "user",
                "content": [{"type": "text", "text": "Only show me the prompts."}],
                "timestamp": 1700000004,
            },
        ],
    }










def test_html_export_escapes_tool_call_names():
    payload = '<img src=x onerror="alert(document.domain)">'

    rendered = _generate_messages_html(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": payload, "arguments": "<b>x</b>"},
                    }
                ],
            }
        ]
    )

    assert payload not in rendered
    assert '&lt;img src=x onerror=&quot;alert(document.domain)&quot;&gt;' in rendered
    assert "&lt;b&gt;x&lt;/b&gt;" in rendered




def test_export_record_count_switches_unit_for_prompt_only_exports():
    assert export_record_count([_sample_session()]) == (1, "session")
    assert export_record_count([_sample_session()], only="user-prompts") == (
        2,
        "prompt",
    )


def test_prompt_export_keeps_the_live_request_and_steer_without_their_wrappers():
    handoff = f"{SUMMARY_PREFIX}\nold summary detail\n{_SUMMARY_END_MARKER}"
    marker = f"{STEER_MARKER_OPEN}\nUse the second file.\n{STEER_MARKER_CLOSE}"
    session = {"id": "history", "messages": [
        {"id": 10, "role": "user", "content": handoff, "_compressed_summary": True},
        {"id": 11, "role": "user", "content": "internal event", "display_kind": "hidden"},
        {"id": 12, "role": "user", "content": f"{handoff}\n\nCompare these files.",
         "_compressed_summary": True, "display_kind": "hidden", "platform_message_id": "m12"},
        {"id": 13, "role": "user", "display_kind": "steer", "content": "Compare these files.", "api_content": marker},
        {"id": 14, "role": "user", "content": "Explain this literal:\n" + marker},
    ]}
    original = json.dumps(session)
    records = [json.loads(line) for line in render_sessions_export([session], only="user-prompts").splitlines()]
    assert [(row["index"], row["message_id"], row["text"]) for row in records] == [
        (1, 12, "Compare these files."),
        (2, 13, "Use the second file."),
        (3, 14, "Explain this literal:\n" + marker),
    ]
    assert records[0]["event_id"] == "m12"
    assert export_record_count([session], only="user-prompts") == (3, "prompt")
    md = render_sessions_export([session], fmt="md", only="user-prompts")
    assert "old summary detail" not in md and "internal event" not in md
    assert md.count("Compare these files.") == 1 and "Message ID: `13`" in md
    assert json.dumps(session) == original
    assert json.loads(render_sessions_export([session])) == session


def test_prompt_export_after_compaction_keeps_archived_questions(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "sample", "cli")
        seed_messages(db, "sample", {"role": "user", "content": "First question"},
                      {"role": "assistant", "content": "First answer"})
        db.messages.compact("sample", [NewMessage.from_live({
            "role": "user", "content": f"{SUMMARY_PREFIX}\nEarlier work\n{_SUMMARY_END_MARKER}",
            "_compressed_summary": True,
        })], watermark=db.messages.active_watermark("sample"))
        seed_messages(db, "sample", {"role": "user", "content": "Next question"})
    before = (tmp_path / "state.db").read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", "-", "--session-id", "sample", "--only", "user-prompts",
    ])
    main_mod.main()
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["text"] for row in records] == ["First question", "Next question"]
    assert (tmp_path / "state.db").read_bytes() == before


def test_sessions_export_cli_prompt_only_stdout(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "sess-123", "cli")
        seed_messages(store, "sess-123", *({"role": message["role"], "content": message["content"]}
                                           for message in _sample_session()["messages"]))
    before = path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        ["hermes", "sessions", "export", "-", "--session-id", "sess", "--only", "user-prompts"],
    )

    main_mod.main()

    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]
    assert [record["text"] for record in records] == [
        "Why is login broken?",
        "Only show me the prompts.",
    ]
    assert path.read_bytes() == before


