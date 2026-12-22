"""Discovery describes the session's models without attributing individual messages."""

import json
from unittest.mock import patch

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, UsageDelta
from persistence_assembly import open_persistence, profile_scope
from tools.session_search_tool import session_search


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        db.sessions.create(NewSession(session_id="demo", source="cli", model="model-a"))
        db.sessions.set_title("demo", "Old project")
        db.messages.append("demo", NewMessage(role="user", content="build a zebra widget"))
        db.messages.append("demo", NewMessage(role="assistant", content="zebra widget built"))
        db.sessions.update_model("demo", "model-b", provider="custom")
        yield db


def test_switch_without_usage_does_not_relabel_the_matched_reply(store):
    result = json.loads(session_search(query="zebra", role_filter="assistant", persistence=store))
    hit, = result["results"]
    assert hit["matched_role"] == "assistant"
    assert "model" not in hit, hit.get("model")
    assert hit["current_model"] == "model-b"
    assert "models_used" not in hit
    assert "individual messages" in result["model_note"]


@pytest.mark.parametrize("query, scope", [("zebra", {}), ("Old project", {}), ("zebra", {"session_id": "demo"})])
def test_model_history_is_batched_and_excludes_auxiliary_calls(store, query, scope):
    for model in ("model-b", "model-a"):
        store.usage.queue_usage("demo", UsageDelta(route=BillingRoute(model, "custom"), api_call_count=1))
    store.usage.record_auxiliary_usage("demo", "vision", model="image-model")
    store.sessions.update_model("demo", "model-c", provider="custom")
    with patch.object(store.usage, "main_models_by_session", wraps=store.usage.main_models_by_session) as read:
        results = json.loads(session_search(query=query, persistence=store, **scope))["results"]
    read.assert_called_once_with(("demo",))
    assert len(results) == (2 if scope else 1)
    for hit in results:
        assert hit["current_model"] == "model-c"
        assert hit["models_used"] == ["model-a", "model-b"]
        assert "model" not in hit


def test_unavailable_usage_does_not_hide_search_results(store):
    with patch.object(store.usage, "main_models_by_session", side_effect=OSError("temporarily unavailable")):
        hit, = json.loads(session_search(query="zebra", persistence=store))["results"]
    assert hit["current_model"] == "model-b"
    assert "models_used" not in hit


def test_model_lookup_only_reads_visible_sessions_and_scrubs_names(store):
    store.sessions.create(NewSession(session_id="excluded", source="cli"))
    store.messages.append("excluded", NewMessage(role="user", content="another zebra widget"))
    secret = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    store.usage.queue_usage("demo", UsageDelta(route=BillingRoute(secret), api_call_count=1))
    store.sessions.update_model("demo", secret, provider="custom")
    with patch.object(store.usage, "main_models_by_session", wraps=store.usage.main_models_by_session) as read:
        raw = session_search(query="zebra", persistence=store, exclude_session_ids=["excluded"])
    read.assert_called_once_with(("demo",))
    hit, = json.loads(raw)["results"]
    assert hit["models_used"] == [hit["current_model"]]
    assert secret not in raw
