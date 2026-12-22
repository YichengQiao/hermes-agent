"""The OpenRouter picker must use the catalog for this profile's endpoint (#174810)."""

import io
import json

import pytest

from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_cli import model_catalog, models
from hermes_cli.model_switch_providers import _live_or_curated_ids

GLOBAL = "https://openrouter.ai/api/v1"
EU = "https://eu.openrouter.ai/api/v1"
US = "https://us.openrouter.ai/api/v1"


@pytest.fixture
def catalogs(monkeypatch):
    calls = []
    rows = {GLOBAL: ["global/only"], EU: ["eu/only", "no/tools"], US: ["us/only"]}

    def serve(request, **kwargs):
        assert request.get_header("Authorization") is None
        calls.append(request.full_url)
        base = request.full_url.removesuffix("/models")
        if base not in rows:
            raise OSError("catalog offline")
        ids = rows[base]
        data = [{"id": mid, "supported_parameters": [] if mid == "no/tools" else ["tools"]} for mid in ids]
        return io.BytesIO(json.dumps({"data": data}).encode())

    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.setattr(models, "_get_model_config_dict", dict)
    monkeypatch.setattr(models, "_urlopen_model_catalog_request", serve)
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models",
                        lambda: [(mid, "") for mid in ("global/only", "eu/only", "us/only", "no/tools")])
    return calls, rows


def test_picker_revalidates_both_caches_when_the_endpoint_changes(catalogs, monkeypatch):
    calls, _ = catalogs
    assert models.cached_provider_model_ids("openrouter") == ["global/only"]
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU + "/")
    assert models.cached_provider_model_ids("openrouter") == ["eu/only"]
    assert _live_or_curated_ids("openrouter", {}) == ["eu/only"]
    token = set_secret_scope({"OPENROUTER_BASE_URL": US})
    try:
        assert _live_or_curated_ids("openrouter", {}) == ["us/only"]
    finally:
        reset_secret_scope(token)
    assert calls == [f"{base}/models" for base in (GLOBAL, EU, US)]


def test_cold_nonblocking_picker_does_not_suggest_global_models(catalogs, monkeypatch):
    calls, _ = catalogs
    assert _live_or_curated_ids("openrouter", {}) == ["global/only"]
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    refreshes = []
    monkeypatch.setattr(models, "_spawn_swr_refresh", refreshes.append)
    incomplete = set()
    assert _live_or_curated_ids("openrouter", {"openrouter": ["global/only"]},
                                non_blocking=True, incomplete=incomplete) == []
    assert incomplete == {"openrouter"}
    assert calls == [GLOBAL + "/models"]
    assert refreshes == ["openrouter"]


def test_failed_refresh_only_reuses_a_same_endpoint_snapshot(catalogs, monkeypatch):
    calls, rows = catalogs
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    assert models.model_ids() == ["eu/only"]
    del rows[EU]
    assert models.model_ids(force_refresh=True) == ["eu/only"]
    monkeypatch.setenv("OPENROUTER_BASE_URL", US)
    del rows[US]
    assert models.model_ids() == []
    assert calls == [EU + "/models", EU + "/models", US + "/models"]


def test_no_curated_match_never_resurrects_the_global_list(catalogs, monkeypatch):
    _, rows = catalogs
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    rows[EU] = ["regional/new", "no/tools"]
    assert models.model_ids() == ["regional/new"]
    rows[EU] = ["no/tools"]
    assert models.model_ids(force_refresh=True) == []
    assert models.model_ids() == []


def test_forced_refresh_drops_previously_available_regional_models(catalogs, monkeypatch):
    _, rows = catalogs
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    assert models.cached_provider_model_ids("openrouter") == ["eu/only"]
    rows[EU] = []
    assert models.cached_provider_model_ids("openrouter", force_refresh=True) == []
    assert models.cached_provider_model_ids("openrouter") == []


def test_configured_inference_route_takes_precedence_over_env(catalogs, monkeypatch):
    calls, _ = catalogs
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    monkeypatch.setattr(models, "_get_model_config_dict", lambda: {"provider": "openrouter", "base_url": US})
    assert models.model_ids() == ["us/only"]
    assert calls == [US + "/models"]


def test_regional_listing_does_not_seed_global_capabilities(catalogs, monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", EU)
    monkeypatch.setattr(models, "_openrouter_reasoning_caps_cache", None)
    assert models.model_ids() == ["eu/only"]
    assert models._openrouter_reasoning_caps_cache is None
    assert EU not in models._openrouter_catalog_disk_path().read_text(encoding="utf-8")


def test_non_http_override_is_not_opened_as_a_catalog(catalogs, monkeypatch):
    calls, _ = catalogs
    monkeypatch.setenv("OPENROUTER_BASE_URL", "file:///invalid-catalog")
    assert models.model_ids() == []
    assert not calls
