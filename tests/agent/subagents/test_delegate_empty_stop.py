"""A delegated check can return no text. Exercise the actual child loop and parent result."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  context_length: 128000\nauxiliary:\n  title_generation:\n    enabled: false\n"
    )
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            message = {"role": "assistant", "content": "" if len(requests) == 1 else '{"ok":true}'}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            response = {
                "id": "chatcmpl-test", "model": "test-model", "created": 0, "choices": [choice],
                "usage": {"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100},
            }
            self.send_response(200)
            if request.get("stream"):
                self.send_header("Content-Type", "text/event-stream")
                choice["delta"] = choice.pop("message")
                body = f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode()
            else:
                self.send_header("Content-Type", "application/json")
                body = json.dumps(response).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def parent(provider):
    from run_agent import AIAgent

    url, _ = provider
    parent = AIAgent(model="test-model", provider="openai-compat", api_key="test-key", base_url=url,
                     quiet_mode=True, enabled_toolsets=["delegation"], skip_context_files=True, skip_memory=True,
                     save_trajectories=False, max_iterations=10)
    try:
        yield parent
    finally:
        parent.close()


@pytest.mark.parametrize("stream,limit", [(False, None), (True, None), (True, 1)], ids=["json", "sse", "last-call"])
def test_delegated_empty_stop(provider, parent, monkeypatch, stream, limit):
    from agent.subagents import spawn

    build = spawn._build_child_preserving_parent_tools

    def build_child(**kwargs):
        child = build(**kwargs)
        child._disable_streaming = not stream
        return child

    monkeypatch.setattr(spawn, "_build_child_preserving_parent_tools", build_child)
    _, requests = provider
    result = json.loads(spawn.delegate_task(goal="Run the quiet check.", background=False, parent_agent=parent,
                                           max_iterations=limit))
    entry = result["results"][0]
    assert [bool(r.get("stream")) for r in requests] == [stream]
    assert entry["summary"] == ""
    assert entry["status"] == entry["exit_reason"] == "completed"
    assert entry["api_calls"] == 1 and not entry["truncated"] and "error" not in entry


def test_schema_requires_a_reply(provider, parent):
    from agent.subagents.spawn import delegate_task

    _, requests = provider
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    result = json.loads(delegate_task(goal="Check status.", background=False, parent_agent=parent, output_schema=schema))
    entry = result["results"][0]
    assert len(requests) == 2
    assert entry["schema_valid"] and json.loads(entry["summary"]) == {"ok": True}
    assert not entry.get("schema_retries")


def test_user_turn_recovers_normally(provider, parent):
    _, requests = provider
    result = parent.run_conversation(user_message="Check status.")
    assert len(requests) == 2
    assert result["final_response"] == '{"ok":true}'


@pytest.mark.parametrize("case", ["missing-stop", "dropped-call", "reasoning", "generated", "after-tool", "refusal", "error"])
def test_ambiguous_empty_is_not_a_quiet_completion(case):
    from agent.transports.types import NormalizedResponse, Usage
    from agent.turn_empty_response import _empty_delegate_stop

    agent = SimpleNamespace(platform="subagent", _delegate_depth=1, api_mode="chat_completions")
    raw = SimpleNamespace(content="", refusal="refused" if case == "refusal" else None)
    finish = {"missing-stop": None, "dropped-call": "tool_calls"}.get(case, "stop")
    response = SimpleNamespace(choices=[SimpleNamespace(message=raw, finish_reason=finish)])
    if case == "error":
        response.error = "unavailable"
    message = NormalizedResponse("", None, finish or "stop", reasoning="thinking" if case == "reasoning" else None,
                                 usage=Usage(completion_tokens=int(case == "generated")))
    messages = [{"role": "user", "content": "Check."}]
    if case == "after-tool":
        messages.append({"role": "tool", "content": "done"})
    assert not _empty_delegate_stop(agent, message, response, message.finish_reason, messages)
