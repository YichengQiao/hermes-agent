"""Finish compression-exhaustion queue moves interrupted by a gateway restart."""
from dataclasses import dataclass

from persistence.core.errors import StoreUnavailable


@dataclass(frozen=True)
class PendingRehome:
    """Stored in the same routing entry as the replacement, only for exhaustion resets."""
    owner: str  # admission identity, possibly the root of a compressed transcript
    previous: str
    target: str

    @classmethod
    def parse(cls, data):
        if isinstance(data, dict):
            fields = [data.get(k) for k in ('owner', 'previous', 'target')]
            if all(isinstance(v, str) and v for v in fields):
                return cls(*fields)
        return None


def recover_queue_moves(routes, store, epoch):
    """Run under exclusive profile ownership, before admissions.recover fences started turns.

    This is the same move the old epoch could have committed. Only queued messaging rows
    move. The started turn stays behind for ordinary crash recovery. A crash after the move
    but before clearing its marker leaves nothing to move on the next boot.
    """
    for entry in routes.pending_rehomes():
        pending = entry.pending_rehome
        if not pending or pending.target != entry.session_id:
            continue
        # The routing index is shared across profiles, the admission ledgers are not.
        owner = routes._persistence_for_key(entry.session_key)
        if owner is None or owner.scope.hermes_home_key != store.scope.hermes_home_key:
            continue
        rows = store.admissions.list(session_id=pending.owner)
        queued = [r for r in rows if r.status == 'queued' and r.principal_id.startswith('messaging:')]
        if queued:
            if any(r.payload.get('native_text_v1', {}).get('route') != entry.session_key for r in queued):
                raise StoreUnavailable('Exhaustion queue does not belong to the replacement route')
            if store.sessions.get(entry.session_id) is None:
                # The routing snapshot precedes even the creation of the new transcript.
                routes.finish_session_reset(entry, pending.previous, entry.display_name)
            moved = store.admissions.rehome_queued(
                epoch=epoch, old_session_id=pending.owner, new_session_id=entry.session_id,
                principal_prefix='messaging:')
            if not moved:
                raise StoreUnavailable('Exhaustion queue is still fenced on the old session')
        routes.clear_pending_rehome(entry)
