"""External drain refuses new writes while the serving owner finishes already accepted input."""
import pytest

from gateway.run import GatewayRunner
from gateway.session_contract import Submission
from gateway.session_runtime_workers import uncounted_runtime_work
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit


def _owner(tmp_path, monkeypatch):
    db, owner = _authority(tmp_path, monkeypatch)
    runner = owner.runner
    runner.session_authority = owner
    runner._running = True
    runner._external_drain_active = False
    runner._active_work_count = lambda: uncounted_runtime_work(runner)
    runner._serving_state = lambda: 'running'
    runner._update_runtime_status = lambda status: None
    return db, owner


@pytest.mark.asyncio
@pytest.mark.parametrize('restart_wait', [False, True])
async def test_external_drain_overrides_even_restart_queueing(tmp_path, monkeypatch, restart_wait):
    db, owner = _owner(tmp_path, monkeypatch)
    runner = owner.runner
    runner._draining = restart_wait
    runner.session_runtime_descriptor = {'drain_reason': 'restart_wait'}
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    request = Submission('new', REF, {'text': 'hello'}, 'queue')
    with db:
        GatewayRunner._enter_external_drain(runner)
        with pytest.raises(AuthorityRefusal, match='runtime_draining'):
            await owner.submit(ACTOR, request, queue_while_restarting=restart_wait)
        assert owner.gate_refusal(queue_only=restart_wait).reason == 'runtime_draining'
        assert not db.admissions.list(session_id='s', pending_only=False)
        GatewayRunner._exit_external_drain(runner)
        assert (await owner.submit(ACTOR, request, queue_while_restarting=restart_wait)).status == 'queued'


@pytest.mark.asyncio
async def test_maintenance_begins_after_submit_preflight_before_durable_write(tmp_path, monkeypatch):
    db, owner = _owner(tmp_path, monkeypatch)
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    admit = SQLiteAdmissionRepository.admit

    def delayed_admit(self, **kwargs):
        owner.runner._external_drain_active = True
        return admit(self, **kwargs)

    monkeypatch.setattr(SQLiteAdmissionRepository, 'admit', delayed_admit)
    with db:
        with pytest.raises(AuthorityRefusal, match='runtime_draining'):
            await _submit(owner, 'during-write')
        assert not db.admissions.list(session_id='s', pending_only=False)


@pytest.mark.asyncio
@pytest.mark.parametrize('shutdown', [False, True])
async def test_claim_of_accepted_input_checks_shutdown_inside_the_write(tmp_path, monkeypatch, shutdown):
    db, owner = _owner(tmp_path, monkeypatch)
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    claim = SQLiteAdmissionRepository.claim
    committed = []

    def delayed_claim(self, **kwargs):
        owner.runner._external_drain_active = True
        owner.runner._draining = shutdown
        result = claim(self, **kwargs)
        committed.append(result.admission_id)
        return result

    monkeypatch.setattr(SQLiteAdmissionRepository, 'claim', delayed_claim)
    with db:
        receipt = await _submit(owner, 'accepted')
        if shutdown:
            with pytest.raises(AuthorityRefusal, match='runtime_draining'):
                await owner._claim_next(REF, owner.sessions['s'])
            assert not committed
            assert db.admissions.get(admission_id=receipt.admission_id).status == 'queued'
        else:
            claimed, _ = await owner._claim_next(REF, owner.sessions['s'])
            assert committed == [claimed['admission_id']] == [receipt.admission_id]
