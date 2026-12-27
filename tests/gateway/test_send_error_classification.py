"""Tests for structured send-error classification (SendResult.error_kind).

Covers the platform-neutral ``classify_send_error`` vocabulary in
``gateway/platforms/base.py`` and its wiring into the Telegram adapter's
``send()`` failure path, so consumers can branch on a typed category instead
of substring-matching the raw provider message.
"""

import pytest

from gateway.platforms.base import (
    SEND_ERROR_KINDS,
    SendResult,
    classify_send_error,
)


class _FakeBadRequest(Exception):
    """Stand-in for a provider BadRequest carrying a message string."""


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Message_too_long", "too_long"),
        ("Bad Request: message is too long", "too_long"),
        ("Bad Request: can't parse entities: unsupported start tag", "bad_format"),
        ("Bad Request: can't find end of the entity", "bad_format"),
        ("Forbidden: bot was blocked by the user", "forbidden"),
        ("Forbidden: user is deactivated", "forbidden"),
        ("Bad Request: not enough rights to send text messages", "forbidden"),
        ("Bad Request: chat not found", "not_found"),
        ("Bad Request: message to edit not found", "not_found"),
        ("Too Many Requests: retry after 12", "rate_limited"),
        ("Flood control exceeded", "rate_limited"),
        ("ConnectError: connection refused", "transient"),
        ("ConnectTimeout", "transient"),
        ("503 Service Unavailable", "transient"),
        ("HTTP/1.1 503", "transient"),
        ("HTTP 503: upstream busy", "transient"),
        ("service unavailable", "transient"),
        ("503", "transient"),
        ("HTTP 503: retry after 12", "rate_limited"),
        ("message 503 was rejected", "unknown"),
        ("HTTP 5030", "unknown"),
        ("some entirely novel provider message", "unknown"),
        ("", "unknown"),
    ],
)
def test_classify_send_error_text(text, expected):
    assert classify_send_error(None, text) == expected


def _telegram_with_send_error(error):
    from unittest.mock import AsyncMock, MagicMock

    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    cfg = PlatformConfig(enabled=True, token="fake-token", extra={})
    adapter = TelegramAdapter(cfg)

    bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=error)
    bot.send_chat_action = AsyncMock()
    # Force the legacy (non-rich) path and a connected bot.
    adapter._bot = bot
    adapter._rich_messages_enabled = False
    return adapter


def test_telegram_send_failure_populates_error_kind():
    """Telegram send() failures carry a typed error_kind alongside error."""
    import asyncio

    adapter = _telegram_with_send_error(Exception("Bad Request: can't parse entities: bad tag"))
    result = asyncio.run(adapter.send("123", "<b>broken"))
    assert result.success is False
    assert result.error_kind in SEND_ERROR_KINDS


def test_unavailable_service_does_not_override_delivery_metadata():
    from hermes_cli.observability.shared_metrics_gateway import delivery_failure_class

    failure = SendResult(success=False, error="503 Service Unavailable")
    assert delivery_failure_class(failure) == "network"
    failure.error_kind = "forbidden"
    assert delivery_failure_class(failure) == "forbidden"


@pytest.mark.asyncio
async def test_telegram_ambiguous_503_is_transient_but_never_resent():
    adapter = _telegram_with_send_error(OSError("503 Service Unavailable"))
    result = await adapter._send_with_retry("123", "hello")

    adapter._bot.send_message.assert_awaited_once()
    assert not result.success and not result.retryable
    assert result.raw_response["delivery_uncertain"]
    assert result.error_kind == "transient"
