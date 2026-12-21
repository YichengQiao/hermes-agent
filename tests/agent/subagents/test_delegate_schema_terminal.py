"""Exercise schema correction across the child loop, including exit explanations."""

import json

import httpx
import pytest


@pytest.fixture
def run_child(tmp_path, monkeypatch):
    from agent.subagents.spawn import delegate_task
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  context_length: 128000\nauxiliary:\n  title_generation:\n    enabled: false\n"
    )
    monkeypatch.setattr("agent.turn_empty_response.interruptible_backoff_sleep", lambda *a, **kw: None)
    requests = []
    replies = []

    def respond(self, request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        content = replies.pop(0) if replies else '{"city":"Berlin"}'
        message = {"role": "assistant", "content": content}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        tokens = 6 if content else 0
        response = {
            "id": "chatcmpl-test", "model": "test-model", "created": 0, "choices": [choice],
            "usage": {"prompt_tokens": 100, "completion_tokens": tokens, "total_tokens": 100 + tokens},
        }
        if requests[-1].get("stream"):
            choice["delta"] = choice.pop("message")
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode())
        return httpx.Response(200, json=response)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    parent = AIAgent(
        model="test-model", provider="openai-compat", api_key="test-key", base_url="http://127.0.0.1:1/v1",
        quiet_mode=True, enabled_toolsets=["delegation"], skip_context_files=True,
        skip_memory=True, save_trajectories=False, max_iterations=10,
    )

    def run(*answers):
        replies.extend(answers)
        result = json.loads(delegate_task(
            goal="Return the city.", background=False, parent_agent=parent,
            output_schema={"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}},
        ))
        return len(requests), result["results"][0]

    try:
        yield run
    finally:
        parent.close()


def test_exhausted_empty_turn_does_not_trigger_schema_repair(run_child):
    count, entry = run_child("", "")
    assert count == 2, entry
    assert entry["api_calls"] == 2
    assert entry["status"] == "failed"
    assert entry["exit_reason"] == "error"
    assert entry["failure_reason"] == "empty_response"
    assert entry["schema_valid"] is False
    assert "schema_retries" not in entry


def test_exhausted_empty_repair_preserves_first_answer_and_errors(run_child):
    partial = '{"zip":"10115"}'
    count, entry = run_child(partial, "", "")
    assert count == 3, entry
    assert entry["api_calls"] == 3
    assert entry["summary"] == partial, entry
    assert entry["status"] == "completed"
    assert entry["schema_valid"] is False
    assert entry["schema_retries"] == 1
    assert any("city" in error for error in entry["schema_errors"])


def test_schema_repair_can_still_produce_valid_output(run_child):
    count, entry = run_child('{"zip":"10115"}', '{"city":"Berlin"}')
    assert count == 2, entry
    assert entry["schema_valid"] is True
    assert entry["schema_retries"] == 1
    assert json.loads(entry["summary"]) == {"city": "Berlin"}
