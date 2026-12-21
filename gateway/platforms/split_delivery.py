"""Carry a known unsent split remainder from inline retries into ledger redelivery."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SplitResume:
    # Only the adapter that understands this wire format can send these already formatted chunks.
    format: str
    delivered_ids: tuple[str, ...]
    chunks: tuple[str, ...]
    reply_to: str | None
    routing: dict[str, str | int | bool]

    @classmethod
    def read(cls, adapter, data):
        if not isinstance(data, dict) or data.get("format") != getattr(type(adapter), "SPLIT_RESUME_FORMAT", None):
            return None
        ids, chunks, anchor = data.get("delivered_ids"), data.get("chunks"), data.get("reply_to")
        if not isinstance(data.get("format"), str) or (anchor is not None and not isinstance(anchor, str)):
            return None
        for items in (ids, chunks):
            if not isinstance(items, (tuple, list)) or not items or not all(isinstance(s, str) and s for s in items):
                return None
        routing = data.get("routing", {})
        if not isinstance(routing, dict):
            return None
        allowed = getattr(type(adapter), "SPLIT_RESUME_ROUTING", ())
        route = {k: v for k, v in routing.items() if k in allowed and isinstance(v, (str, int))}
        return cls(data["format"], tuple(ids), tuple(chunks), anchor, route)


def split_checkpoint(adapter, result, reply_to, metadata=None):
    """Never persist raw responses, live callbacks, or the uncertain chunk of a timed-out send."""
    raw = getattr(result, "raw_response", None)
    if not isinstance(raw, dict) or not raw.get("partial_overflow") or raw.get("delivery_uncertain"):
        return None
    saved = SplitResume.read(adapter, dict(
        format=getattr(type(adapter), "SPLIT_RESUME_FORMAT", None), reply_to=reply_to, routing=metadata or {},
        delivered_ids=raw.get("delivered_message_ids"), chunks=raw.get("undelivered_chunks")))
    if saved is None or len(saved.delivered_ids) != raw.get("delivered_chunks"):
        return None
    if len(saved.delivered_ids) + len(saved.chunks) != raw.get("total_chunks"):
        return None
    return json.dumps(asdict(saved), ensure_ascii=False)


async def send_claimed(adapter, row, content, metadata):
    """Resume a known tail without reformatting it. Otherwise keep the marked full resend."""
    from gateway.platforms.base import SendResult

    saved = None
    if row.get("split_resume"):
        try:
            saved = SplitResume.read(adapter, json.loads(row["split_resume"]))
        except (ValueError, TypeError):
            pass  # unreadable old checkpoint: same policy as an unknown delivery
    if saved is not None:
        previous = SendResult(success=False, raw_response={
            "partial_overflow": True, "undelivered_chunks": saved.chunks,
            "delivered_message_ids": saved.delivered_ids, "delivered_chunks": len(saved.delivered_ids),
            "total_chunks": len(saved.delivered_ids) + len(saved.chunks)})
        route = {**(metadata or {}), **saved.routing}
        result = await adapter._resume_partial_send(
            row["chat_id"], previous, reply_to=saved.reply_to, metadata=route)
        if result is None:
            # The matching adapter could not resume (e.g. disconnected). Keep the checkpoint
            # for the reconnect sweep rather than posting the visible prefix a second time.
            return SendResult(success=False, error="send_path_degraded", split_resume=row["split_resume"])
        if not result.success:
            result.split_resume = split_checkpoint(adapter, result, saved.reply_to, route)
        return result
    result = await adapter.send(chat_id=row["chat_id"], content=content, metadata=metadata)
    if isinstance(result, SendResult) and not result.success:
        result.split_resume = split_checkpoint(adapter, result, None, metadata)
    return result
