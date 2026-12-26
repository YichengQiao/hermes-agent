"""A transcript returned by a tool is data, even when it contains a complete handoff (#175511)."""

import json

import pytest

from agent import context_compressor as cc
from session_rules import turns


def _round(key, output="ok " * 80):
    call = {"id": key, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": key, "content": output}]


@pytest.fixture
def handoff(monkeypatch):
    monkeypatch.setattr(cc, "get_model_context_length", lambda *a, **kw: 100_000)
    compressor = cc.ContextCompressor(model="test/model", config_context_length=100_000, protect_first_n=0,
                                      protect_last_n=3, quiet_mode=True)
    compressor.tail_token_budget = 50
    carrier, result = _round("original")
    carrier["content"] = "Checking the timetable."
    summary = cc.SUMMARY_PREFIX + "\n## Goal\nPlan a train trip."
    compressor._merge_summary_into_tail_row(carrier, summary, "assistant", False)
    compressor._reappend_inflight_user_task(
        [{"role": "user", "content": "earlier"}, carrier, result], {"role": "user", "content": "Find the next train."}
    )
    return compressor, carrier


@pytest.mark.parametrize("source", ["tool", "json", "notice", "assistant", "tail"])
def test_compaction_keeps_the_current_request_and_tool_output(handoff, monkeypatch, source):
    compressor, carrier = handoff
    quoted = carrier["content"]
    rows = _round("quoted", "Transcript follows:\n" + quoted)
    if source == "json":
        rows[1]["content"] = json.dumps({"snippet": " ".join(quoted.split())}, ensure_ascii=False)
    elif source == "notice":
        rows = [{"role": "user", "display_kind": "internal_notification",
                 "content": "[IMPORTANT: Background process p completed.]\n" + quoted}]
    elif source == "assistant":
        rows = _round("quoted")
        rows[0]["content"] = "The file says: " + quoted
    prompts = []

    def summarize(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return {"choices": [{"message": {"content": "## Goal\nCheck the forecast."}, "finish_reason": "stop"}]}

    monkeypatch.setattr(cc, "call_llm", summarize)
    current = "Will it rain today?"
    history = [{"role": "user", "content": "past"}, {"role": "assistant", "content": "done"},
               {"role": "user", "content": current}]
    rounds = [row for i in range(5) for row in _round(f"call-{i}")]
    history.extend(rounds + rows if source == "tail" else rows + rounds)
    output = compressor.compress(history, force=True)
    if source == "tail":
        kept = [row["content"] for row in output if row.get("tool_call_id") == "quoted"]
        assert kept == ["Transcript follows:\n" + quoted]
    assert prompts and not prompts[0].startswith("PREVIOUS SUMMARY:")
    restated = [row["content"].split(cc._INFLIGHT_TASK_REPLAY_HEADER)[-1].strip() for row in output
                if row["role"] == "user" and cc._INFLIGHT_TASK_REPLAY_HEADER in row["content"]]
    assert restated == [current]


def test_repaired_assistant_still_carries_the_request_after_reload(handoff):
    compressor, carrier = handoff
    merged, _ = turns._merge_consecutive_assistants([{"role": "assistant", "content": "Earlier reply."}, carrier])
    assert len(merged) == 1
    reloaded = {key: merged[0][key] for key in ("role", "content", "tool_calls")}
    assert reloaded["content"].startswith("Earlier reply.\n")
    assert compressor._has_merged_inflight_replay(reloaded)


@pytest.mark.parametrize("source", ["answered", "current", "first-kept", "notice", "reply"])
def test_next_compaction_uses_its_own_summary(handoff, monkeypatch, source):
    compressor, carrier = handoff
    quote = carrier["content"]
    question = {"role": "user", "content": "What does this mean?\n" + quote}
    task = {"role": "user", "content": "Will it rain today?"}
    history = [{"role": "system", "content": "Help."}, {"role": "user", "content": "past"},
               {"role": "assistant", "content": "done"}]
    rounds = [row for i in range(8) for row in _round(f"call-{i}")]
    notice = {"role": "user", "display_kind": "internal_notification",
              "content": "[Background process p heartbeat #1 — still running after 60s]\n" + quote}
    call, result = _round("last", "ok")
    call["content"] = "The file says: " + quote
    compressor.protect_first_n, tail = {
        "answered": (0, [question, {"role": "assistant", "content": "A transcript."}, task, *rounds]),
        "current": (3, [question, *rounds]),
        "first-kept": (0, [*rounds[:-4], question, *rounds[-4:]]),
        "notice": (0, [task, *rounds, notice]),
        "reply": (3, [task, *rounds, call, result]),
    }[source]
    history.extend(tail)
    prompts = []

    def summarize(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return {"choices": [{"message": {"content": "## Goal\nCheck the forecast."}, "finish_reason": "stop"}]}

    monkeypatch.setattr(cc, "call_llm", summarize)
    once = compressor.compress(history, force=True)
    assert not prompts[0].startswith("PREVIOUS SUMMARY:")
    assert question["content"] == "What does this mean?\n" + quote
    if source == "current":
        replay = compressor._find_inflight_user_task(once)
        assert cc._request_text_as_typed(replay["content"]).startswith("What does this mean?")
    turns.repair_message_sequence(None, once)
    more = [row for i in range(8) for row in _round(f"more-{i}")]
    restarted = cc.ContextCompressor(model="test/model", config_context_length=100_000,
                                     protect_first_n=compressor.protect_first_n, protect_last_n=3, quiet_mode=True)
    restarted.tail_token_budget = 50
    restarted.compress([*once, *more], force=True)
    assert len(prompts) == 2
    previous = prompts[1].partition("PREVIOUS SUMMARY:")[2].partition("NEW TURNS TO INCORPORATE:")[0]
    assert "Check the forecast." in previous


def test_quoted_handoff_on_replayed_tool_call_keeps_one_live_boundary(handoff):
    compressor, carrier = handoff
    call, _ = _round("latest")
    text = "The file says: " + carrier["content"]
    call["content"] = text
    call["anthropic_content_blocks"] = [
        {"type": "text", "text": text},
        {"type": "tool_use", "id": "latest", "name": "terminal", "input": {}},
    ]
    compressor._merge_summary_into_tail_row(call, cc.SUMMARY_PREFIX + "\nCheck the forecast.", "assistant", False)

    blocks = call["anthropic_content_blocks"]
    assert [b["id"] for b in blocks if b["type"] == "tool_use"] == ["latest"]
    wire = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert wire.count(cc._MERGED_SUMMARY_DELIMITER) == 1
    assert "Plan a train trip." in wire and "Check the forecast." in wire


def test_replay_header_in_a_later_text_part_belongs_to_the_quote(handoff):
    compressor, carrier = handoff
    before, frame, after = carrier["content"].partition(cc._INFLIGHT_TASK_REPLAY_HEADER)
    assert frame
    question = {"role": "user", "content": [
        {"type": "text", "text": "What does this mean?\n" + before},
        {"type": "text", "text": frame + after},
    ]}
    own = {"role": "user", "content": cc.SUMMARY_PREFIX + "\nWeather.\n" + cc._SUMMARY_END_MARKER}
    compressor._reappend_inflight_user_task([own], question)
    assert cc._request_text_as_typed(own["content"]).startswith("What does this mean?")
    assert "Find the next train." in own["content"]
    assert question["content"][1]["text"] == frame + after


def test_repaired_tool_call_quoting_a_standalone_handoff_does_not_create_a_task(handoff):
    compressor, _ = handoff
    own = {"role": "assistant", "content": cc.SUMMARY_PREFIX + "\nWeather.\n" + cc._SUMMARY_END_MARKER}
    quoted = {"role": "user", "content": cc.SUMMARY_PREFIX + "\nTransport.\n" + cc._SUMMARY_END_MARKER}
    compressor._reappend_inflight_user_task([quoted], {"role": "user", "content": "Find the next train."})
    call, result = _round("read")
    call["content"] = "The file says: " + quoted["content"]
    merged, _ = turns._merge_consecutive_assistants([own, call, result])
    assert len(merged) == 2
    assert "Find the next train." in merged[0]["content"]
    assert compressor._find_inflight_user_task(merged) is None
