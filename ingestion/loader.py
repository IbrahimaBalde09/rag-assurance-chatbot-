"""Chargement des documents source (fichiers .txt)."""
from pathlib import Path


def load_txt_documents(folder_path: Path) -> list[dict]:
    """Charge tous les fichiers .txt d'un dossier.

    Retourne une liste de dicts {"source": nom_fichier, "text": contenu}.
    Les fichiers vides sont ignorés.
    """
    documents = []

    for file_path in sorted(folder_path.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8").strip()
        # Normalise les fins de ligne (les fichiers d'origine étaient en CRLF)
        content = content.replace("\r\n", "\n").replace("\r", "\n")

        if content:
            documents.append({"source": file_path.name, "text": content})

    return documents
