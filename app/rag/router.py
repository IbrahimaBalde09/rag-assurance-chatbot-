"""Routeur de domaine : classifie une question dans un des domaines connus
par comptage de mots-clés.

Limite connue et assumée : c'est une heuristique simple, pas un classifieur
appris. Elle est rapide, sans dépendance, et suffisante pour orienter le
filtrage du retriever — mais elle peut se tromper sur des formulations
indirectes ou ambiguës. Sa précision est mesurée dans evaluation/.
Si le corpus grandit significativement, remplacer par un classifieur
(ex: régression logistique sur embeddings, ou petit modèle fine-tuné).
"""

DOMAIN_KEYWORDS = {
    "auto": [
        "voiture", "auto", "automobile", "accident", "constat",
        "conducteur", "franchise auto", "bris de glace", "tous risques",
        "responsabilité civile auto", "véhicule",
    ],
    "sante": [
        "santé", "maladie", "arrêt maladie", "médecin", "hospitalisation",
        "mutuelle", "remboursement santé", "consultation", "optique",
        "dentaire", "indemnités journalières", "prévoyance",
    ],
    "habitation": [
        "habitation", "maison", "appartement", "locataire", "propriétaire",
        "incendie", "dégât des eaux", "vol", "multirisque habitation",
        "logement", "sinistre habitation",
    ],
    "banque_immobilier": [
        "banque", "immobilier", "prêt", "crédit", "emprunteur",
        "assurance emprunteur", "carte bancaire", "paiement", "fraude",
        "achat immobilier", "hypothèque", "mensualité", "taux", "quotité",
    ],
}


class DomainRouter:
    def __init__(self, domain_keywords: dict[str, list[str]] | None = None):
        self.domain_keywords = domain_keywords or DOMAIN_KEYWORDS

    def score(self, query: str) -> dict[str, int]:
        q = query.lower()
        scores = {domain: 0 for domain in self.domain_keywords}
        for domain, keywords in self.domain_keywords.items():
            for kw in keywords:
                if kw in q:
                    scores[domain] += 1
        return scores

    def detect_domain(self, query: str) -> str:
        scores = self.score(query)
        best_domain = max(scores, key=scores.get)
        if scores[best_domain] == 0:
            return "general"
        return best_domain
