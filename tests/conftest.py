import json
import pickle
from pathlib import Path

import faiss
import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

TEST_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SAMPLE_CHUNKS = [
    {"id": 0, "source": "assurance_auto.txt", "chunk_id": 0, "domain": "auto",
     "text": "La garantie responsabilité civile auto est obligatoire et couvre les dommages aux tiers.", "n_tokens": 15},
    {"id": 1, "source": "assurance_auto.txt", "chunk_id": 1, "domain": "auto",
     "text": "En cas d'accident, l'assuré doit déclarer le sinistre dans un délai de cinq jours ouvrés.", "n_tokens": 16},
    {"id": 2, "source": "assurance_sante.txt", "chunk_id": 0, "domain": "sante",
     "text": "Le remboursement santé dépend du contrat, du niveau de garantie et du type de soin.", "n_tokens": 15},
    {"id": 3, "source": "assurance_habitation.txt", "chunk_id": 0, "domain": "habitation",
     "text": "La garantie dégât des eaux couvre les fuites et infiltrations accidentelles au domicile.", "n_tokens": 14},
]


@pytest.fixture(scope="session")
def test_vectorstore_dir(tmp_path_factory) -> Path:
    """Construit un petit index FAISS de test, une seule fois par session."""
    vectorstore_dir = tmp_path_factory.mktemp("vectorstore")

    model = SentenceTransformer(TEST_EMBEDDING_MODEL)
    texts = [c["text"] for c in SAMPLE_CHUNKS]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(vectorstore_dir / "faiss_index.bin"))

    with open(vectorstore_dir / "documents.pkl", "wb") as f:
        pickle.dump(SAMPLE_CHUNKS, f)

    with open(vectorstore_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"n_chunks": len(SAMPLE_CHUNKS)}, f)

    return vectorstore_dir
