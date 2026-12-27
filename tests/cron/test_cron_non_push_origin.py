"""Cron deliver=origin on a non-push surface (#69304).

An api_server turn binds ``async_delivery=False``: its adapter's ``send()`` is a stub, so a
job that captured ``origin.platform="api_server"`` ran fine (``last_status=ok``) while every
fire recorded ``last_delivery_error`` and nothing reached the creator. Both legs are covered:
a non-push session never stamps an origin (so the creation-time local-only notice fires), and
a job already stamped with such an origin resolves to the configured home channel instead.
"""

import json

import pytest

from gateway.session_context import clear_session_vars, set_session_vars


def test_non_push_session_stamps_no_origin_and_gets_creation_notice():
    from cron.job_args import _local_delivery_notice, _origin_from_env

    tokens = set_session_vars(platform="api_server", chat_id="desk-1", session_key="desk-1",
                              async_delivery=False)
    try:
        origin = _origin_from_env()
        notice = _local_delivery_notice({"id": "j", "deliver": "origin", "origin": origin}, None)
    finally:
        clear_session_vars(tokens)
    assert origin is None
    assert notice

    # Control: a push-capable platform keeps its origin.
    tokens = set_session_vars(platform="telegram", chat_id="777", session_key="tg", async_delivery=True)
    try:
        assert _origin_from_env()["platform"] == "telegram"
    finally:
        clear_session_vars(tokens)


def test_stamped_api_server_origin_falls_back_to_home_channel(monkeypatch):
    from cron import scheduler_delivery as sd

    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "12345")
    job = {"id": "old", "deliver": "origin", "origin": {"platform": "api_server", "chat_id": "desk-1"}}
    targets = sd._resolve_delivery_targets(job)
    assert [(t["platform"], t["chat_id"], t["_resolved_from"]) for t in targets] == [
        ("telegram", "12345", "origin_fallback")]
    # Control: a push-capable origin is delivered as written.
    job["origin"] = {"platform": "discord", "chat_id": "42"}
    assert sd._resolve_delivery_targets(job)[0]["platform"] == "discord"


def test_non_push_session_creation_notice_names_home_channel_fallback(monkeypatch):
    """With a home channel configured the rerouted job must still tell the creating client where
    the report goes (the api_server client never sees it); a push-capable session stays silent."""
    from cron.job_args import _local_delivery_notice, _origin_from_env

    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "12345")
    tokens = set_session_vars(platform="api_server", chat_id="desk-1", session_key="desk-1",
                              async_delivery=False)
    try:
        notice = _local_delivery_notice({"id": "j", "deliver": "origin", "origin": _origin_from_env()}, None)
    finally:
        clear_session_vars(tokens)
    assert notice and "telegram:12345" in notice

    tokens = set_session_vars(platform="telegram", chat_id="777", session_key="tg", async_delivery=True)
    try:
        assert _local_delivery_notice(
            {"id": "j", "deliver": "origin", "origin": _origin_from_env()}, None) is None
    finally:
        clear_session_vars(tokens)


def test_suggestions_accept_origin_shares_the_non_push_guard():
    from hermes_cli.suggestions_cmd import _resolve_origin

    tokens = set_session_vars(platform="api_server", chat_id="desk-1", session_key="desk-1",
                              async_delivery=False)
    try:
        assert _resolve_origin() is None
    finally:
        clear_session_vars(tokens)
    tokens = set_session_vars(platform="telegram", chat_id="777", session_key="tg", async_delivery=True)
    try:
        assert _resolve_origin()["chat_id"] == "777"
    finally:
        clear_session_vars(tokens)


@pytest.fixture
def create_from_session(tmp_path, monkeypatch, make_cron_provider):
    from cron import jobs
    from tools import cronjob_consent, cronjob_tools

    approved = []
    provider = make_cron_provider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(cronjob_consent.NewJobConsent, "__call__", lambda self, job: approved.append(job))

    def create(platform="custom-webui", **targets):
        tokens = set_session_vars(platform=platform, chat_id="chat-1", session_key="chat-1")
        try:
            return json.loads(cronjob_tools.registry.dispatch("cronjob_manage", {
                "action": "create", "schedule": "every 1h", "prompt": "Check", **targets}))
        finally:
            clear_session_vars(tokens)

    with jobs.use_cron_store(tmp_path / "cron"):
        yield create, approved


@pytest.mark.parametrize("targets", [
    {}, {"deliver": "origin"}, {"deliver": ["local", "origin"]},
    {"deliver": "local", "failure_deliver": "telegram:123, origin"},
])
def test_unknown_origin_refused_before_approval_or_registration(create_from_session, monkeypatch, targets):
    from cron import jobs

    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "777")
    create, approved = create_from_session
    result = create(**targets)
    assert not result["success"]
    assert all(word in result["error"] for word in ("origin", "custom-webui", "local"))
    assert not approved and not jobs.list_jobs()


def test_unknown_origin_allows_other_destinations_and_inbox_default(create_from_session, monkeypatch):
    from types import SimpleNamespace

    create, _ = create_from_session
    for destination in ("local", "telegram:123"):
        assert create(deliver=destination)["deliver"] == destination
    monkeypatch.setattr("gateway.session_policy.active_policy", lambda: SimpleNamespace(source="gui"))
    monkeypatch.setattr("cron.inbox._in_bot_chat", lambda: False)
    assert create(deliver="origin")["deliver"] == "inbox"


def test_registered_plugin_origin_needs_no_home_channel(create_from_session):
    from cron.jobs import get_job
    from gateway.platform_registry import PlatformEntry, platform_registry

    create, _ = create_from_session
    platform_registry.register(PlatformEntry(
        name="cron-test-push", label="Push", adapter_factory=lambda cfg: None, check_fn=lambda: True))
    try:
        job = get_job(create("cron-test-push")["job_id"])
        assert job["deliver"] == "origin"
        assert job["origin"]["platform"] == "cron-test-push"
    finally:
        platform_registry.unregister("cron-test-push")


def test_primary_route_can_serve_a_platform_missing_from_this_profile(create_from_session, monkeypatch):
    create, _ = create_from_session
    monkeypatch.setattr("cron.scheduler_preflight.shared_route_serves",
                        lambda t: t["platform"] == "routed" and t["chat_id"] == "chat-1")
    assert create("routed", deliver="origin")["success"]
