from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.rag.pipeline import RAGPipeline
from tests.conftest import TEST_EMBEDDING_MODEL


@pytest.fixture
def pipeline(test_vectorstore_dir, monkeypatch):
    settings = Settings(
        vectorstore_dir=test_vectorstore_dir,
        embedding_model=TEST_EMBEDDING_MODEL,
        openai_api_key="test-key",
        min_relevance_score=0.2,
        database_url="sqlite:///:memory:",
    )
    p = RAGPipeline(settings)

    p.generator.generate_with_context = AsyncMock(
        return_value=("Réponse basée sur le contexte.", {"total_tokens": 42})
    )
    p.generator.generate_general = AsyncMock(
        return_value=("Réponse générale.", {"total_tokens": 20})
    )
    return p


@pytest.mark.asyncio
async def test_pipeline_uses_context_when_relevant(pipeline):
    result = await pipeline.run("Quel délai pour déclarer un accident de voiture ?")

    assert result["used_context"] is True
    assert result["domain"] == "auto"
    pipeline.generator.generate_with_context.assert_awaited_once()
    pipeline.generator.generate_general.assert_not_called()


@pytest.mark.asyncio
async def test_pipeline_falls_back_to_general_when_irrelevant(pipeline):
    # Score de similarité trop faible attendu -> doit basculer en mode général
    pipeline.settings.min_relevance_score = 1.1  # seuil impossible à atteindre

    result = await pipeline.run("Quelle est la couleur du ciel ?")

    assert result["used_context"] is False
    pipeline.generator.generate_general.assert_awaited_once()


@pytest.mark.asyncio
async def test_pipeline_result_contains_metrics(pipeline):
    result = await pipeline.run("Ma maison a eu un dégât des eaux")

    assert "metrics" in result
    assert "retrieval_ms" in result["metrics"]
    assert "generation_ms" in result["metrics"]
    assert result["metrics"]["total_tokens"] in (20, 42)


def test_retrieval_query_enriches_short_follow_up():
    history = [
        {"role": "user", "content": "Que couvre l'assurance habitation ?"},
        {"role": "assistant", "content": "Elle couvre..."},
    ]
    q = RAGPipeline.build_retrieval_query("Et pour un locataire ?", history)
    assert q == "Que couvre l'assurance habitation ? Et pour un locataire ?"


def test_retrieval_query_unchanged_without_history():
    assert RAGPipeline.build_retrieval_query("Et pour un locataire ?", []) == "Et pour un locataire ?"


@pytest.mark.asyncio
async def test_pipeline_passes_history_to_generator(pipeline):
    history = [
        {"role": "user", "content": "Quel délai pour déclarer un accident de voiture ?"},
        {"role": "assistant", "content": "Cinq jours ouvrés."},
    ]
    await pipeline.run("Et en cas de vol ?", history=history)
    called = pipeline.generator.generate_with_context.await_args or pipeline.generator.generate_general.await_args
    assert called.kwargs["history"] == history


@pytest.mark.asyncio
async def test_generator_without_key_raises_clean_error():
    from app.rag.generator import LLMUnavailableError, ResponseGenerator

    gen = ResponseGenerator(api_key="", model="gpt-4o-mini")
    with pytest.raises(LLMUnavailableError):
        await gen.generate_general("Bonjour", "general")
