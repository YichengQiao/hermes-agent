"""Agent settings in the interactive setup wizard."""

from argparse import Namespace

import pytest

import hermes_yaml as yaml
from hermes_cli import setup, setup_quick
from hermes_cli.config import get_config_path, load_config
from hermes_cli.setup import setup_agent_settings


def test_setup_agent_settings_prefers_config_over_stale_env(tmp_path, monkeypatch, capsys):
    """Config.yaml wins even when a stale .env value disagrees.

    Regression guard for the bug where `.env HERMES_MAX_ITERATIONS=60`
    from an old `hermes setup` run shadowed `agent.max_turns: 500` in
    config.yaml. The wizard must now display the config value.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    config = {
        "agent": {"max_turns": 500},  # user bumped this in config.yaml
        "display": {"tool_progress": "all"},
        "compression": {"threshold": 0.50},
    }

    prompt_answers = iter(["500", "all", "0.5"])

    # Simulate stale .env value — the wizard must ignore this.
    monkeypatch.setattr(
        "hermes_cli.setup.get_env_value",
        lambda key: "60" if key == "HERMES_MAX_ITERATIONS" else "",
    )
    monkeypatch.setattr("hermes_cli.setup.prompt", lambda *args, **kwargs: next(prompt_answers))
    monkeypatch.setattr("hermes_cli.setup.prompt_choice", lambda *args, **kwargs: 4)
    monkeypatch.setattr("hermes_cli.setup.save_env_value", lambda *args, **kwargs: None)

    removed_keys: list[str] = []
    monkeypatch.setattr(
        "hermes_cli.setup.remove_env_value",
        lambda key: (removed_keys.append(key), True)[1],
    )
    monkeypatch.setattr("hermes_cli.setup.save_config", lambda *args, **kwargs: None)

    setup_agent_settings(config)

    out = capsys.readouterr().out
    # Config value wins
    assert "Press Enter to keep 500." in out
    assert "Press Enter to keep 60." not in out
    # And the stale .env entry gets cleaned up
    assert "HERMES_MAX_ITERATIONS" in removed_keys


@pytest.fixture
def wizard_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(setup, "is_interactive_stdin", lambda: True)
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    path = get_config_path()
    assert path.parent == tmp_path
    path.write_text("agent: {}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize("cap", [None, 37])
def test_first_install_preserves_turn_limit(wizard_home, monkeypatch, mode, cap, capsys):
    # A profile can have settings before it has provider credentials.
    if cap is not None:
        wizard_home.write_text(f"agent:\n  max_turns: {cap}\n", encoding="utf-8")
    monkeypatch.setattr(setup, "get_env_value", lambda key: None)
    monkeypatch.setattr("hermes_cli.auth.get_active_provider", lambda: None)
    monkeypatch.setattr("hermes_cli.anon_auth.free_inference_active", lambda: False)
    monkeypatch.setattr(setup, "offer_agent_import", lambda home: "")
    monkeypatch.setattr(setup_quick, "first_run_power_rows", lambda *_: [("own", "Own provider")])
    monkeypatch.setitem(setup_quick._POWER_FLOWS, "own", lambda config: None)
    monkeypatch.setattr(setup, "prompt_choice", lambda *_: 0 if mode == "quick" else 1)
    for name in ("setup_model_provider", "setup_terminal_backend", "setup_gateway", "setup_tools",
                 "_print_setup_summary", "_record_setup_completed"):
        monkeypatch.setattr(setup, name, lambda *a, **kw: None)

    setup.run_setup_wizard(Namespace())

    assert "Applied recommended defaults" in capsys.readouterr().out
    saved = yaml.safe_load(wizard_home.read_text(encoding="utf-8")) or {}
    agent = saved.get("agent", {})
    assert load_config()["agent"]["max_turns"] == cap
    if cap is None:
        assert "max_turns" not in agent


@pytest.mark.parametrize(("cap", "answer", "expected"), [
    (None, "", None), (37, "", 37), (37, "unlimited", None), (37, "0", None),
    (37, "-1", None), (37, " InFiNiTe ", None), (None, "81", 81), (150, "", 150),
    (37, "oops", 37), (37, "0.5", 37), (37, "1e999", 37),
])
def test_setup_agent_round_trips_turn_limit(wizard_home, monkeypatch, capsys, cap, answer, expected):
    if cap is not None:
        wizard_home.write_text(f"agent:\n  max_turns: {cap}\n", encoding="utf-8")
    answers = iter([answer, "", ""])
    monkeypatch.setattr("hermes_cli.cli_output.line_input", lambda _: next(answers))

    setup.run_setup_wizard(Namespace(section="agent"))

    output = capsys.readouterr().out
    assert f"Press Enter to keep {cap or 'unlimited'}." in output
    assert ("Invalid" in output) == (answer in {"oops", "0.5", "1e999"})
    assert load_config()["agent"]["max_turns"] == expected
