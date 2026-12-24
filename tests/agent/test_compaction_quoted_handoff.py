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
