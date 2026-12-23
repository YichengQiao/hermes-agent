"""A store Python must reach dependency activation before importing YAML (#174894)."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from venv import EnvBuilder

import pytest

from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugin_host import PluginHost
from hermes_cli.plugin_host_profiles import _extract
from pm.environments import install_state_dir, site_packages, venv_python


@pytest.fixture
def store_python(tmp_path, monkeypatch):
    """Run both real host entry points without the test interpreter's automatic site setup."""
    bare = tmp_path / "bare"
    EnvBuilder(with_pip=False).create(bare)
    monkeypatch.setattr(sys, "executable", str(venv_python(bare)))
    home = tmp_path / "home"
    secondary = home / "profiles" / "other"
    secondary.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    state = install_state_dir(Path(project_root_str()))
    venv = state / "environments" / "current" / "venv"
    site = site_packages(venv)
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").touch()
    # Let PM's site.addsitedir supply the suite's dependencies only after bootstrap.
    paths = [p for p in sys.path if p and os.path.isabs(p)]
    (site / "dependencies.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")
    (site / "host_runtime_probe.py").write_text("NAME = 'pmprobe'\n", encoding="utf-8")
    (state / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8",
    )
    return secondary


@pytest.mark.platforms("any")
def test_secondary_dashboard_imports_runtime_dependencies(store_python, tmp_path):
    api = tmp_path / "api"
    api.mkdir()
    (api / "plugin_api.py").write_text("""
from fastapi import APIRouter
from host_runtime_probe import NAME

router = APIRouter()

@router.get("/capabilities")
async def capabilities():
    return {"runtime": NAME}
""", encoding="utf-8")
    manager = SimpleNamespace(home_path=store_python, owner_home=store_python, _plugins={})
    host = PluginHost(manager)
    try:
        response = host.asgi_request("runtime-probe", str(api), "plugin_api.py", "GET",
                                     "/capabilities", "", [], b"", timeout=30)
        assert response["status"] == 200
        assert json.loads(response["body"]) == {"runtime": "pmprobe"}
    finally:
        host.shutdown()


@pytest.mark.platforms("any")
def test_profile_extraction_imports_runtime_dependencies(store_python, tmp_path):
    plugin = tmp_path / "provider"
    plugin.mkdir()
    (plugin / "__init__.py").write_text("""
from host_runtime_probe import NAME
from providers import register_provider
from providers.base import ProviderProfile

register_provider(ProviderProfile(name=NAME, base_url="https://example.invalid"))
""", encoding="utf-8")
    payload = _extract(plugin, "_hermes_runtime_provider")
    assert "error" not in payload, payload
    assert [p["name"] for p in payload["profiles"]] == ["pmprobe"]
