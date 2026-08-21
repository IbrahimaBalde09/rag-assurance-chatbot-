from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


class FakePipeline:
    async def run(self, query: str) -> dict:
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
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")

    import app.main as main_module

    monkeypatch.setattr(main_module, "RAGPipeline", MagicMock(return_value=FakePipeline()))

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
