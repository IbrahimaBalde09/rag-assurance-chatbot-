import pytest

from app.rag.router import DomainRouter


@pytest.fixture
def router():
    return DomainRouter()


@pytest.mark.parametrize(
    "query,expected_domain",
    [
        ("J'ai eu un accident de voiture, que dois-je faire ?", "auto"),
        ("Quel est le remboursement pour une consultation médecin ?", "sante"),
        ("Ma maison a subi un dégât des eaux", "habitation"),
        ("Je veux changer mon assurance emprunteur pour mon prêt immobilier", "banque_immobilier"),
        ("Quelle est la capitale de la France ?", "general"),
    ],
)
def test_detect_domain(router, query, expected_domain):
    assert router.detect_domain(query) == expected_domain


def test_detect_domain_is_case_insensitive(router):
    assert router.detect_domain("MA VOITURE A EU UN ACCIDENT") == "auto"


def test_score_returns_all_domains(router):
    scores = router.score("test")
    assert set(scores.keys()) == set(router.domain_keywords.keys())


def test_empty_query_returns_general(router):
    assert router.detect_domain("") == "general"
