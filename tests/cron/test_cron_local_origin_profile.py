"""A local cron origin belongs to the chat's profile store (#177212)."""
import json
from types import SimpleNamespace

import pytest

from cron.jobs import list_jobs
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.cronjob_tools import cronjob


def _create(home, *, platform="local", profile="green", **kwargs):
    scope = set_hermes_home_override(home)
    tokens = set_session_vars(platform=platform, chat_id="chat", profile=profile)
    try:
        return json.loads(cronjob(action="create", schedule="every 1h", prompt="Check", **kwargs))
    finally:
        clear_session_vars(tokens)
        reset_hermes_home_override(scope)


@pytest.mark.parametrize("targets", [
    {},
    {"deliver": "origin"},
    {"deliver": ["local", "origin"]},
    {"deliver": "local", "failure_deliver": "origin"},
])
def test_local_origin_must_be_created_in_its_chat_profile(tmp_path, monkeypatch, targets):
    root = tmp_path / "state"
    owner = root / "profiles" / "green"
    owner.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))

    refused = _create(root, **targets)
    assert refused["success"] is False
    assert "profile" in refused["error"] and "origin" in refused["error"]
    assert list_jobs() == []
    assert _create(owner, **targets)["success"] is True


def test_only_known_local_origin_mismatches_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert _create(tmp_path, deliver="local")["success"]
    assert _create(tmp_path, platform="telegram", deliver="origin")["success"]
    assert _create(tmp_path, profile="", deliver="origin")["success"]

    # A Desktop job can resolve "origin" to the job profile's inbox before validation.
    monkeypatch.setattr("gateway.session_policy.active_policy", lambda: SimpleNamespace(source="gui"))
    assert _create(tmp_path, deliver="origin")["deliver"] == "inbox"

    # Script-only jobs cannot file into the inbox. The local origin is still their destination.
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "report.py").write_text("print('report')\n", encoding="utf-8")
    result = _create(tmp_path, deliver="origin", no_agent=True, script="report.py")
    assert result["success"] is False and "profile" in result["error"]
