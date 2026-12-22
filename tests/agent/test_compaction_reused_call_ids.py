"""A resumed session may reuse a tool call ID in a later assistant round."""

import json
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor, _collect_ghosted_skill_names
from agent.context_compressor_window import summary_view


@pytest.fixture
def compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        return ContextCompressor(model="test/model", quiet_mode=True, protect_first_n=1, protect_last_n=2)


def _round(name, args, content, call_id="dup"):
    call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


def _history(later_id):
    return [
        {"role": "user", "content": "Check the file."},
        *_round("read_file", {"path": "source.txt"}, "original line\n" * 100),
        *_round("write_file", {"path": "later.txt"}, '{"error":"permission denied"}', later_id),
        {"role": "assistant", "content": "The write failed."},
    ]


def test_later_write_cannot_relabel_a_read(compressor):
    rows = _history("dup")
    pruned, _ = compressor._prune_old_tool_results(rows, protect_tail_count=1, min_prune_chars=200)
    assert pruned[2]["content"].startswith("[read_file]")
    assert "source.txt" in pruned[2]["content"]


def test_fallback_actions_match_distinct_ids(compressor):
    actions = compressor._fallback_anchors(_history("dup"))["completed"]
    assert actions == compressor._fallback_anchors(_history("distinct"))["completed"]


def test_summary_window_keeps_clarify_filter_when_later_id_repeats(compressor):
    notice = "[oneshot mode: no user available. Make the most reasonable assumption you can and continue.]"
    rows = [
        {"role": "user", "content": "Check the file."},
        *_round("clarify", {}, json.dumps({"question": "?" * 500, "user_response": notice})),
        *_round("read_file", {"path": "source.txt"}, "line\n" * 500),
        {"role": "assistant", "content": "Done."},
    ]
    plan, _ = compressor._prune_old_tool_results(rows, protect_tail_count=1, min_prune_chars=200)
    view = summary_view(plan, rows, 1, 5)
    assert view[2]["content"] == "[clarify] asked user a question"
    assert view[4] == rows[4]


def test_failed_skill_load_does_not_replace_an_earlier_loaded_skill():
    rows = [
        *_round("skill_view", {"name": "release-checks"}, "Instructions"),
        *_round("skill_view", {"name": "deploy"}, '{"error":"missing skill"}'),
    ]
    assert _collect_ghosted_skill_names(rows) == ["release-checks"]


def test_orphan_result_cannot_borrow_a_future_call(compressor):
    rows = _history("dup")
    del rows[1]
    pruned, _ = compressor._prune_old_tool_results(rows, protect_tail_count=1, min_prune_chars=200)
    assert "later.txt" not in pruned[1]["content"]
    assert "write_file" not in pruned[1]["content"]


def test_out_of_order_parallel_results_keep_their_own_calls(compressor):
    rows = _history("dup")
    other, result = _round("read_file", {"path": "other.txt"}, "other line\n" * 100, "parallel")
    rows[1]["tool_calls"].extend(other["tool_calls"])
    rows.insert(2, result)
    pruned, _ = compressor._prune_old_tool_results(rows, protect_tail_count=1, min_prune_chars=200)
    assert "other.txt" in pruned[2]["content"]
    assert "source.txt" in pruned[3]["content"]
