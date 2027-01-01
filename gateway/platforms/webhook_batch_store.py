"""Unfinished cron webhook deliveries, separate from the expiring replay receipts.

Keep only the already-rendered per-run input in the owning profile, never headers, signing
material or the raw request. Each file survives both the quiet window and execution.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from utils.files import atomic_json_write

logger = logging.getLogger(__name__)


def _path(home: Path, route: str, delivery: str) -> Path:
    identity = json.dumps([route, delivery]).encode()
    return home / "webhook_batches" / (hashlib.sha256(identity).hexdigest() + ".json")


def save(home: Path, route: str, delivery: str, now: float, batch: dict) -> bool:
    """A long-running batch can outlive the replay receipt's TTL."""
    path = _path(home, route, delivery)
    if path.exists():
        return False
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_json_write(path, dict(batch, at=now, route_name=route, delivery_id=delivery),
                      mode=0o600, fsync_dir=True)
    return True


def forget(home: Path, route: str, delivery: str) -> None:
    _path(home, route, delivery).unlink(missing_ok=True)


def finish(home: Path, events) -> None:
    for event in events:
        forget(home, event.route_name, event.delivery_id)


def load(home: Path) -> list[dict]:
    saved = []
    for path in (home / "webhook_batches").glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in
                    ("route_name", "delivery_id", "job", "profile", "event_type", "prompt")):
                raise ValueError("invalid batch record")
            if not isinstance(row.get("at"), (float, int)) or path != _path(home, row["route_name"], row["delivery_id"]):
                raise ValueError("invalid batch identity")
        except (ValueError, OSError):
            logger.exception("[webhook] Cannot restore queued event %s", path.name)
            continue
        saved.append(row)
    return sorted(saved, key=lambda row: row["at"])
