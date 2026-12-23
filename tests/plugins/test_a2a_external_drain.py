"""A reversible gateway drain closes message intake but leaves running A2A tasks reachable."""

import asyncio

import pytest

from gateway import drain_control
from plugins.platforms.a2a import protocol
from tests.plugins.test_a2a_plugin import _make_live_adapter, _post_json, _send_body


@pytest.mark.asyncio
async def test_external_drain_refuses_only_new_messages(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for key in ("A2A_BEARER_TOKEN", "A2A_PEER_TOKENS", "A2A_PUBLIC_URL", "A2A_TRUSTED_PEERS", "A2A_RATE_LIMIT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("A2A_HOST", "127.0.0.1")
    adapter, base = _make_live_adapter(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()
    handle = adapter.handle_message

    async def hold_first(event):
        if not started.is_set():
            started.set()
            await release.wait()
        await handle(event)

    adapter.handle_message = hold_first

    async def post(body):
        return await asyncio.to_thread(_post_json, base + "/", body)

    assert await adapter.connect()
    first = asyncio.create_task(post(_send_body("already running")))
    try:
        await asyncio.wait_for(started.wait(), 10)
        drain_control.write_drain_request(home=tmp_path)
        for method in ("SendMessage", "SendStreamingMessage", "message/send", "message/stream"):
            response = await post({**_send_body("try later"), "method": method, "id": method})
            assert response == protocol.jsonrpc_error(method, -32053, "runtime_draining")

        listing = await post({"jsonrpc": "2.0", "id": "list", "method": "ListTasks"})
        task, = listing["result"]["tasks"]
        assert task["status"]["state"] == protocol.STATE_WORKING
        release.set()
        assert (await first)["result"]["id"] == task["id"]
        read = await post({"jsonrpc": "2.0", "id": "get", "method": "GetTask", "params": {"id": task["id"]}})
        assert read["result"]["status"]["state"] == protocol.STATE_COMPLETED

        drain_control.clear_drain_request(home=tmp_path)
        resumed = await post(_send_body("after release"))
        assert resumed["result"]["status"]["state"] == protocol.STATE_COMPLETED
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        await adapter.disconnect()
