"""A2A intake closes before dispatch, but the served owner still owes its accepted queue."""
import asyncio

import pytest

from gateway import drain_control, session_finite
from gateway.run import GatewayRunner
from plugins.platforms.a2a import protocol
from tests.gateway.test_external_drain_admission import _owner
from tests.gateway.test_session_authority_cancel_settlement import _submit
from tests.plugins.test_a2a_peer_ownership import _ALICE, _BOB, _named_peers
from tests.plugins.test_a2a_plugin import _make_live_adapter, _post_json, _send_body
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_drain_finishes_accepted_fifo_while_peers_keep_sending(tmp_path, monkeypatch):
    db, owner = _owner(tmp_path, monkeypatch)
    runner, live = owner.runner, owner.sessions['s']
    _named_peers(monkeypatch)
    monkeypatch.setenv('A2A_HOST', '127.0.0.1')
    for key in ('A2A_PUBLIC_URL', 'A2A_TRUSTED_PEERS', 'A2A_RATE_LIMIT'):
        monkeypatch.delenv(key, raising=False)
    adapter, base = _make_live_adapter(monkeypatch)
    adapter._agents = adapter._load_served_agents({'agents': {'other': {'profile': 'other'}}})
    executed, forwarded, admitted = [], [], {}
    release = {name: asyncio.Event() for name in ('a', 'b')}

    async def execute(authority, ref, row):
        name = row['request_id']
        executed.append(name)
        if name in release:
            await release[name].wait()
        return 'done'

    async def deliver(event):
        name = event.source.chat_id
        receipt = await _submit(owner, name)
        waiter = owner.waiters[receipt.admission_id] = asyncio.get_running_loop().create_future()
        admitted[name] = receipt.admission_id
        await adapter.send(name, await waiter, metadata={'notify': True})

    def forward(*args, **kwargs):
        forwarded.append(args)
        return 'forwarded', protocol.STATE_COMPLETED

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    adapter.handle_message = deliver
    adapter._forward_to_profile = forward

    async def post(headers, body, path=''):
        return await asyncio.to_thread(_post_json, base + '/' + path, body, headers)

    async def sample():
        for method in ('SendMessage', 'SendStreamingMessage', 'message/send', 'message/stream'):
            for peer, path in ((_ALICE, ''), (_BOB, 'other/')):
                response = await post(peer, {**_send_body('new'), 'method': method}, path)
                assert response['error']['message'] == 'runtime_draining'
        listing = {'jsonrpc': '2.0', 'id': 'list', 'method': 'ListTasks'}
        tasks = []
        for peer in (_ALICE, _BOB):
            tasks.extend((await post(peer, listing))['result']['tasks'])
        assert len(tasks) == 2 and not forwarded
        assert (await post(_BOB, listing, 'other/'))['result']['totalSize'] == 0
        return sum(t['status']['state'] not in protocol.TERMINAL_STATES for t in tasks), runner._active_work_count()

    assert await adapter.connect()
    requests = []
    try:
        for name, peer in (('a', _ALICE), ('b', _BOB)):
            requests.append(asyncio.create_task(post(peer, _send_body(name, ctx=name))))
            await async_wait_until(lambda: name in admitted, what=f'{name} admitted')
        await async_wait_until(lambda: executed == ['a'], what='first turn running')
        assert db.admissions.get(admission_id=admitted['b']).status == 'queued'
        drain_control.write_drain_request(home=tmp_path)
        GatewayRunner._enter_external_drain(runner)
        assert await sample() == (2, 1)
        release['a'].set()
        await requests[0]
        await async_wait_until(lambda: executed == ['a', 'b'], what='queued turn running during drain')
        assert await sample() == (1, 1)
        release['b'].set()
        await requests[1]
        await asyncio.wait_for(live.task, 10)
        await async_wait_until(lambda: runner._active_work_count() == 0, what='settlement writes to finish')
        assert await sample() == (0, 0)
        assert all(r.result()['result']['status']['state'] == protocol.STATE_COMPLETED for r in requests)
        assert executed == ['a', 'b'] and not db.admissions.list(session_id='s')
        assert drain_control.clear_drain_request(home=tmp_path)
        GatewayRunner._exit_external_drain(runner)
        assert (await post(_BOB, _send_body('resumed'), 'other/'))['result']['status']['state'] == protocol.STATE_COMPLETED
        assert len(forwarded) == 1
    finally:
        for event in release.values():
            event.set()
        await asyncio.gather(*requests, return_exceptions=True)
        await adapter.disconnect()
        db.close()
