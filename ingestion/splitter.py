"""Découpage des documents en chunks pour l'indexation.

Contrairement à un découpage naïf par nombre de caractères (qui peut couper
au milieu d'un mot ou d'une phrase), ce splitter :
1. découpe le texte en phrases,
2. regroupe les phrases en chunks jusqu'à `chunk_size_tokens` tokens,
3. applique un chevauchement (`chunk_overlap_tokens`) exprimé en phrases
   pour préserver le contexte entre chunks adjacents.

Le compte de tokens utilise tiktoken (encodage cl100k_base) pour rester
cohérent avec les modèles OpenAI utilisés en génération.
"""
import logging
import re

import tiktoken

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý])")

_encoder = None
_encoder_load_attempted = False


def _get_encoder():
    """Charge paresseusement l'encodeur tiktoken.

    tiktoken télécharge son vocabulaire BPE au premier appel. Si le réseau
    est indisponible ou restreint (ex: build Docker sans accès à
    openaipublic.blob.core.windows.net), on bascule sur une approximation
    locale plutôt que de faire planter tout le pipeline d'ingestion.
    """
    global _encoder, _encoder_load_attempted
    if _encoder is not None or _encoder_load_attempted:
        return _encoder

    _encoder_load_attempted = True
    try:
        _encoder = tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # noqa: BLE001 - fallback volontairement large
        logger.warning(
            "tiktoken indisponible (%s) : utilisation d'une approximation de comptage de tokens.",
            exc,
        )
        _encoder = None
    return _encoder


def count_tokens(text: str) -> int:
    encoder = _get_encoder()
    if encoder is not None:
        return len(encoder.encode(text))
    # Approximation : ~1.3 token par mot pour du texte français, cohérent
    # avec les ratios habituels des tokenizers BPE sur des langues latines.
    return max(1, round(len(text.split()) * 1.3))


def split_into_sentences(text: str) -> list[str]:
    """Découpe un texte en phrases en respectant les paragraphes."""
    sentences: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)
    return sentences


def split_text(text: str, chunk_size_tokens: int = 180, overlap_tokens: int = 30) -> list[str]:
    text = text.strip()
    if not text:
        return []

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current_sentences: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)

        # Une phrase seule dépassant la taille max devient son propre chunk
        if sentence_tokens >= chunk_size_tokens:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences, current_tokens = [], 0
            chunks.append(sentence)
            continue

        if current_tokens + sentence_tokens > chunk_size_tokens and current_sentences:
            chunks.append(" ".join(current_sentences))

            # Chevauchement : on garde les dernières phrases jusqu'à overlap_tokens
            overlap_sentences: list[str] = []
            overlap_count = 0
            for s in reversed(current_sentences):
                t = count_tokens(s)
                if overlap_count + t > overlap_tokens:
                    break
                overlap_sentences.insert(0, s)
                overlap_count += t

            current_sentences = overlap_sentences
            current_tokens = overlap_count

        current_sentences.append(sentence)
        current_tokens += sentence_tokens

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def split_documents(
    documents: list[dict], chunk_size_tokens: int = 180, overlap_tokens: int = 30
) -> list[dict]:
    all_chunks = []

    for doc in documents:
        chunks = split_text(doc["text"], chunk_size_tokens=chunk_size_tokens, overlap_tokens=overlap_tokens)

        for i, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "source": doc["source"],
                    "chunk_id": i,
                    "text": chunk,
                    "n_tokens": count_tokens(chunk),
                }
            )

    return all_chunks
