"""Pipeline de construction de l'index vectoriel FAISS.

Usage :
    python -m ingestion.build_index

Étapes : chargement des .txt -> découpage en chunks -> classification du
domaine par nom de fichier -> embeddings -> index FAISS + fichiers de sortie
versionnables (chunks.json en JSON lisible, documents.pkl pour le retriever).
"""
import json
import pickle
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from ingestion.loader import load_txt_documents  # noqa: E402
from ingestion.splitter import split_documents  # noqa: E402

DOMAIN_KEYWORDS_IN_FILENAME = {
    "auto": ["auto", "vehicule", "voiture"],
    "sante": ["sante", "maladie", "prevoyance"],
    "habitation": ["habitation", "logement", "maison"],
    "banque_immobilier": ["banque", "immobilier", "emprunteur", "credit"],
}


def infer_domain(source_name: str) -> str:
    name = source_name.lower()
    for domain, keywords in DOMAIN_KEYWORDS_IN_FILENAME.items():
        if any(kw in name for kw in keywords):
            return domain
    return "general"


def build_index() -> dict:
    settings = get_settings()
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    documents = load_txt_documents(settings.raw_data_dir)
    if not documents:
        raise RuntimeError(f"Aucun document trouvé dans {settings.raw_data_dir}")

    chunks = split_documents(
        documents,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )

    enriched_chunks = [
        {
            "id": i,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "domain": infer_domain(chunk["source"]),
            "text": chunk["text"],
            "n_tokens": chunk["n_tokens"],
        }
        for i, chunk in enumerate(chunks)
    ]

    with open(settings.processed_data_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(enriched_chunks, f, ensure_ascii=False, indent=2)

    model = SentenceTransformer(settings.embedding_model)
    texts = [c["text"] for c in enriched_chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(settings.vectorstore_dir / "faiss_index.bin"))

    with open(settings.vectorstore_dir / "documents.pkl", "wb") as f:
        pickle.dump(enriched_chunks, f)

    manifest = {
        "n_documents": len(documents),
        "n_chunks": len(enriched_chunks),
        "embedding_model": settings.embedding_model,
        "embedding_dimension": dimension,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "domains": sorted({c["domain"] for c in enriched_chunks}),
        "build_time_seconds": round(time.time() - t0, 2),
    }
    with open(settings.vectorstore_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


if __name__ == "__main__":
    result = build_index()
    print(json.dumps(result, ensure_ascii=False, indent=2))
