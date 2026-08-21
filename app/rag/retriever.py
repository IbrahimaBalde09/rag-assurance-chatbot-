"""Retriever vectoriel basé sur FAISS + sentence-transformers."""
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, vectorstore_dir: Path, embedding_model: str):
        index_path = vectorstore_dir / "faiss_index.bin"
        documents_path = vectorstore_dir / "documents.pkl"

        if not index_path.exists() or not documents_path.exists():
            raise FileNotFoundError(
                f"Index introuvable dans {vectorstore_dir}. "
                "Lancez d'abord : python -m ingestion.build_index"
            )

        self.model = SentenceTransformer(embedding_model)
        self.index = faiss.read_index(str(index_path))

        with open(documents_path, "rb") as f:
            self.documents = pickle.load(f)

    def search(self, query: str, domain: str = "general", top_k: int = 5) -> list[dict]:
        query_embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        query_embedding = np.array(query_embedding, dtype=np.float32)

        # On récupère plus large puis on filtre par domaine, pour ne pas
        # perdre de bons résultats simplement parce que le top-k brut est
        # dominé par un autre domaine.
        scores, indices = self.index.search(query_embedding, top_k * 4)

        results = []
        seen_text = set()

        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue

            doc = self.documents[idx]

            if domain != "general" and doc.get("domain") != domain:
                continue

            text = doc["text"].strip()
            if text in seen_text:
                continue
            seen_text.add(text)

            results.append(
                {
                    "source": doc["source"],
                    "chunk_id": doc.get("chunk_id"),
                    "domain": doc.get("domain", "general"),
                    "text": text,
                    "score": float(score),
                }
            )

            if len(results) >= top_k:
                break

        return results
