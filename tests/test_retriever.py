from app.rag.retriever import Retriever
from tests.conftest import TEST_EMBEDDING_MODEL


def test_retriever_returns_results(test_vectorstore_dir):
    retriever = Retriever(vectorstore_dir=test_vectorstore_dir, embedding_model=TEST_EMBEDDING_MODEL)
    results = retriever.search("Quel délai pour déclarer un accident de voiture ?", domain="general", top_k=3)

    assert len(results) > 0
    assert all("score" in r for r in results)
    # Le résultat le plus pertinent doit concerner le domaine auto
    assert results[0]["domain"] == "auto"


def test_retriever_filters_by_domain(test_vectorstore_dir):
    retriever = Retriever(vectorstore_dir=test_vectorstore_dir, embedding_model=TEST_EMBEDDING_MODEL)
    results = retriever.search("garantie", domain="sante", top_k=5)

    assert all(r["domain"] == "sante" for r in results)


def test_retriever_missing_index_raises(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        Retriever(vectorstore_dir=tmp_path, embedding_model=TEST_EMBEDDING_MODEL)


def test_retriever_results_are_sorted_by_relevance(test_vectorstore_dir):
    retriever = Retriever(vectorstore_dir=test_vectorstore_dir, embedding_model=TEST_EMBEDDING_MODEL)
    results = retriever.search("responsabilité civile automobile", domain="general", top_k=4)

    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
