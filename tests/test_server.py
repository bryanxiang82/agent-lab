from __future__ import annotations

import pytest
from fakes import FakeClient, text_response, tool_response
from fastapi.testclient import TestClient

from agent.config import Settings
from agent.session import SessionManager
from agent.tracing import Tracer
from server import create_app

REMOTE = ("203.0.113.5", 50000)
LOCAL = ("127.0.0.1", 50000)
ALICE = {"X-API-Key": "alice-secret"}
BOB = {"Authorization": "Bearer bob-secret"}


@pytest.fixture
def fake_model(monkeypatch, registry):
    """Agents created by the API use a scripted model and the test registry."""
    def install(*responses) -> FakeClient:
        fake = FakeClient(list(responses))
        monkeypatch.setattr("agent.agent.OllamaClient", lambda **_: fake)
        monkeypatch.setattr("agent.agent.get_default_registry", lambda: registry)
        return fake
    return install


def make_client(tmp_db, client=REMOTE, **settings) -> TestClient:
    options = dict(api_keys="alice:alice-secret,bob:bob-secret", db_path=tmp_db)
    options.update(settings)
    config = Settings(**options)
    sessions = SessionManager(db_path=tmp_db, tracer=Tracer(path=None))
    return TestClient(create_app(config, session_mgr=sessions), client=client)


def chat(client, session="s1", message="hi", headers=ALICE):
    return client.post("/chat", json={"session_id": session, "message": message}, headers=headers)


def test_health_needs_no_key(tmp_db):
    response = make_client(tmp_db).get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


def test_missing_or_wrong_key_is_rejected(tmp_db, fake_model):
    fake_model(text_response("hello"))
    client = make_client(tmp_db)

    assert chat(client, headers={}).status_code == 401
    assert chat(client, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/sessions").status_code == 401
    assert chat(client, headers=ALICE).json()["reply"] == "hello"


def test_bearer_header_works(tmp_db, fake_model):
    fake_model(text_response("hi bob"))
    assert chat(make_client(tmp_db), headers=BOB).json()["reply"] == "hi bob"


def test_without_keys_only_local_requests_are_allowed(tmp_db, fake_model):
    fake_model(text_response("local hello"))

    remote = make_client(tmp_db, client=REMOTE, api_keys="")
    assert chat(remote, headers={}).status_code == 403

    local = make_client(tmp_db, client=LOCAL, api_keys="")
    assert chat(local, headers={}).json()["reply"] == "local hello"


def test_users_cannot_see_each_others_sessions(tmp_db, fake_model):
    fake_model(text_response("alice's answer"))
    client = make_client(tmp_db)
    chat(client, session="s1", headers=ALICE)

    assert client.get("/sessions/s1/history", headers=BOB).status_code == 404
    assert client.get("/sessions", headers=BOB).json() == []
    alice_sessions = client.get("/sessions", headers=ALICE).json()
    assert [s["session_id"] for s in alice_sessions] == ["s1"]
    assert client.delete("/sessions/s1", headers=BOB).status_code == 404
    assert client.get("/sessions/s1/history", headers=ALICE).status_code == 200


def test_users_cannot_approve_each_others_tool_calls(tmp_db, fake_model):
    fake_model(tool_response("delete_file", {"path": "a.txt"}), text_response("Deleted."))
    client = make_client(tmp_db)
    pending = chat(client, headers=ALICE).json()["pending_approval"]

    body = {"approval_id": pending["id"], "approved": True}
    assert client.post("/sessions/s1/approval", json=body, headers=BOB).status_code == 409
    assert client.get("/sessions/s1/pending", headers=BOB).json()["pending_approval"] is None
    assert client.post("/sessions/s1/approval", json=body, headers=ALICE).json()["reply"] == "Deleted."


def test_rate_limit_per_user(tmp_db, fake_model):
    fake_model(*[text_response("ok")] * 3)
    client = make_client(tmp_db, rate_limit_per_minute=2)

    assert chat(client).status_code == 200
    assert chat(client).status_code == 200
    blocked = chat(client)
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
    assert chat(client, headers=BOB).status_code == 200


def test_input_validation(tmp_db, fake_model):
    fake_model()
    client = make_client(tmp_db, max_message_chars=20)

    assert chat(client, session="../etc").status_code == 422
    assert chat(client, message="").status_code == 422
    assert chat(client, message="x" * 21).status_code == 413
    assert client.get("/sessions/bad id/history", headers=ALICE).status_code == 422


def test_cors_allows_only_configured_origins(tmp_db):
    client = make_client(tmp_db, cors_origins="http://ui.example")
    preflight = {"Access-Control-Request-Method": "POST"}

    allowed = client.options("/chat", headers={"Origin": "http://ui.example", **preflight})
    denied = client.options("/chat", headers={"Origin": "http://evil.example", **preflight})

    assert allowed.headers.get("access-control-allow-origin") == "http://ui.example"
    assert "access-control-allow-origin" not in denied.headers


def test_settings_reject_malformed_keys():
    with pytest.raises(ValueError):
        _ = Settings(api_keys="no-name-here").principals
