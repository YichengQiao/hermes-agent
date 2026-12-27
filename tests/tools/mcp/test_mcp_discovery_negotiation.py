"""Discovery owns modern version negotiation. Only legacy peers need initialize (#177187)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import ClientSession, MCPError, types
from mcp.client.session import LATEST_MODERN_VERSION

from tools.mcp.connection import MCPServerTask


def _negotiate(session, mode="auto"):
    server = MCPServerTask("peer")
    server._config = {"protocol": mode}
    return asyncio.run(server._negotiate_session(session, 5))


def _mismatch(supported):
    return MCPError(types.UNSUPPORTED_PROTOCOL_VERSION, "Version mismatch", {
        "supported": supported, "requested": LATEST_MODERN_VERSION,
    })


@pytest.mark.parametrize("mode", ["auto", "modern"])
@pytest.mark.parametrize("supported", [["2099-01-01"], None, [{}]], ids=["disjoint", "malformed", "nested"])
def test_discovery_version_error_reaches_the_caller(mode, supported):
    error = _mismatch(supported)
    session = ClientSession(dispatcher=MagicMock())
    session.send_discover = AsyncMock(side_effect=error)
    session.initialize = AsyncMock(side_effect=MCPError(-32601, "Unexpected initialize"))

    with pytest.raises(MCPError) as caught:
        _negotiate(session, mode)

    assert caught.value is error
    session.initialize.assert_not_awaited()


@pytest.mark.parametrize("mode", ["auto", "modern"])
@pytest.mark.parametrize("retry", [False, True])
def test_discovery_offering_a_handshake_version_can_initialize(mode, retry):
    replies = [_mismatch(["2099-01-01", "2025-11-25"])]
    if retry:
        replies.insert(0, _mismatch([LATEST_MODERN_VERSION]))
    session = ClientSession(dispatcher=MagicMock())
    session.send_discover = AsyncMock(side_effect=replies)
    session.initialize = AsyncMock()

    assert _negotiate(session, mode) is session.initialize.return_value
    assert session.send_discover.await_count == len(replies)
    session.initialize.assert_awaited_once_with()


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_sdk_retries_discovery_at_a_mutual_version(retry_succeeds):
    version = LATEST_MODERN_VERSION
    session = ClientSession(dispatcher=MagicMock())
    rejected = _mismatch(["2099-01-01"])
    reply = {"supportedVersions": [version], "capabilities": {}} if retry_succeeds else rejected
    session.send_discover = AsyncMock(side_effect=[_mismatch([version]), reply])
    session.initialize = AsyncMock()

    if retry_succeeds:
        assert isinstance(_negotiate(session), types.DiscoverResult)
    else:
        with pytest.raises(MCPError) as caught:
            _negotiate(session)
        assert caught.value is rejected
    assert session.send_discover.await_count == 2
    session.initialize.assert_not_awaited()


@pytest.mark.parametrize("code", [-32601, -32602, None], ids=["unknown-method", "invalid-params", "older-sdk"])
def test_legacy_negotiation_still_initializes(code):
    session = SimpleNamespace(initialize=AsyncMock())
    if code is not None:
        session.discover = AsyncMock(side_effect=MCPError(code, "Cannot discover (-32022 mentioned in text)"))

    assert _negotiate(session) is session.initialize.return_value
    session.initialize.assert_awaited_once_with()
