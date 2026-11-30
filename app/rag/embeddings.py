"""Encodeur d'embeddings partagé par l'ingestion, le retriever et les tests.

On utilise fastembed (runtime ONNX) plutôt que sentence-transformers (PyTorch) :
même modèle `all-MiniLM-L6-v2`, embeddings équivalents, mais ~10x moins de
mémoire et une image Docker bien plus légère. C'est ce qui permet de faire
tourner l'application sur une offre d'hébergement gratuite (512 Mo de RAM).
"""
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Retourne des vecteurs float32 normalisés (L2), prêts pour un produit scalaire FAISS."""
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


@lru_cache
def get_embedder(model_name: str) -> Embedder:
    """Un seul chargement du modèle par processus (ingestion + retriever + tests)."""
    return Embedder(model_name)
