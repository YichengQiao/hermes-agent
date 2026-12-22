"""The parent needs the child's tool history even when the model no longer does."""

import json
import os
from pathlib import Path


def test_delegate_keeps_completed_calls_across_midturn_compaction(monkeypatch):
    from agent.subagents.spawn import delegate_task
    from hermes_cli import plugins
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home

    stopped = []
    manager = plugins.PluginManager()
    manager._hooks["subagent_stop"] = [lambda **event: stopped.append(event["tool_call_history"])]
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    home = Path(os.environ["HERMES_HOME"])
    files = [home / f"part-{i}.txt" for i in range(8)]
    # The first read fails. Its status must survive even if that round is summarized.
    for path in files[1:]:
        path.write_text("filler line for the transcript\n" * 400)
    with FakeLLMServer([], prompt_tokens_fn=lambda body: len(json.dumps(body)) // 4) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW
                          + "compression:\n  threshold_tokens: 26000\n")
        srv.push(
            ToolCall("read_file", {"path": str(files[0])}, parallel=[("read_file", {"path": str(files[1])})]),
            *(ToolCall("read_file", {"path": str(path)}) for path in files[2:]),
            Text("all read"),
        )
        db = open_persistence(profile_scope(home=home))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")
        try:
            parent._ensure_db_session()
            entry = json.loads(delegate_task(goal="Read the eight parts.", parent_agent=parent))["results"][0]
        finally:
            parent.close()
        requests = srv.main_requests()

    assert entry["summary"] == "all read"
    # The model lost the first round, but both consumers must still see its two calls.
    first_id = requests[1]["messages"][-2]["tool_call_id"]
    assert not any(m.get("tool_call_id") == first_id for m in requests[-1]["messages"])
    trace = entry["tool_trace"]
    assert [Path(t["input_summary"]["targets"]["path"]).name for t in trace] == [p.name for p in files]
    assert trace[0]["status"] == "error"
    assert all(t["status"] == "ok" and t["result_bytes"] > 10000 for t in trace[1:])
    assert len(stopped) == 1
    assert [t["tool_input"] for t in stopped[0]] == [t["input_summary"] for t in trace]
    assert [t["status"] for t in stopped[0]] == [t["status"] for t in trace]
    assert "filler line" not in json.dumps([trace, stopped])
