from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


class FakePipeline:
    def __init__(self):
        self.calls = []

    async def run(self, query: str, history=None) -> dict:
        self.calls.append({"query": query, "history": history or []})
        return {
            "query": query,
            "domain": "auto",
            "answer": "Réponse de test.",
            "sources": [],
            "used_context": False,
            "best_score": 0.0,
            "metrics": {"retrieval_ms": 1.0, "generation_ms": 2.0, "total_ms": 3.0, "total_tokens": 10},
        }


@pytest.fixture
def fake_pipeline():
    return FakePipeline()


@pytest.fixture
def client(monkeypatch, tmp_path, fake_pipeline):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")

    import app.api.chat as chat_module
    import app.main as main_module

    monkeypatch.setattr(main_module, "RAGPipeline", MagicMock(return_value=fake_pipeline))
    monkeypatch.setattr(chat_module, "daily_quota", chat_module.DailyQuota(limit=1000))
    chat_module.limiter.reset()

    with TestClient(main_module.app) as c:
        yield c


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True


def test_chat_endpoint_returns_answer(client):
    res = client.post("/api/chat", json={"message": "Bonjour"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "Réponse de test."
    assert body["domain"] == "auto"
    assert "conversation_id" in body


def test_chat_endpoint_rejects_empty_message(client):
    res = client.post("/api/chat", json={"message": ""})
    assert res.status_code in (400, 422)


def test_chat_endpoint_persists_conversation_id(client):
    first = client.post("/api/chat", json={"message": "Question 1"}).json()
    second = client.post(
        "/api/chat",
        json={"message": "Question 2", "conversation_id": first["conversation_id"]},
    ).json()
    assert first["conversation_id"] == second["conversation_id"]


def test_static_index_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Chatbot IA Assurance" in res.text


def test_health_never_exposes_api_key(client):
    body = client.get("/api/health").json()
    assert "llm_configured" in body
    assert "sk-" not in str(body)


def test_follow_up_question_receives_history(client, fake_pipeline):
    first = client.post("/api/chat", json={"message": "Que couvre l'assurance habitation ?"}).json()
    client.post(
        "/api/chat",
        json={"message": "Et pour un locataire ?", "conversation_id": first["conversation_id"]},
    )
    history = fake_pipeline.calls[-1]["history"]
    assert [t["role"] for t in history] == ["user", "assistant"]
    assert history[0]["content"] == "Que couvre l'assurance habitation ?"


def test_daily_quota_blocks_when_exhausted(client, monkeypatch):
    import app.api.chat as chat_module

    monkeypatch.setattr(chat_module, "daily_quota", chat_module.DailyQuota(limit=1))
    assert client.post("/api/chat", json={"message": "Q1"}).status_code == 200
    res = client.post("/api/chat", json={"message": "Q2"})
    assert res.status_code == 429
    assert "quota" in res.json()["detail"]


def test_llm_failure_returns_503_without_leaking_details(client, fake_pipeline):
    from app.rag.generator import LLMUnavailableError

    async def boom(query, history=None):
        raise LLMUnavailableError("AuthenticationError: invalid key sk-secret")

    fake_pipeline.run = boom
    res = client.post("/api/chat", json={"message": "Bonjour"})
    assert res.status_code == 503
    assert "sk-" not in res.text


def test_security_headers_present(client):
    res = client.get("/api/health")
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors" in res.headers["Content-Security-Policy"]
