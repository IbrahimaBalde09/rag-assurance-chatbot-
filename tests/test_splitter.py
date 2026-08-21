from ingestion.splitter import count_tokens, split_documents, split_into_sentences, split_text


def test_split_into_sentences_basic():
    text = "Première phrase. Deuxième phrase ! Troisième phrase ?"
    sentences = split_into_sentences(text)
    assert sentences == ["Première phrase.", "Deuxième phrase !", "Troisième phrase ?"]


def test_split_into_sentences_respects_paragraphs():
    text = "Paragraphe un. Toujours un.\n\nParagraphe deux."
    sentences = split_into_sentences(text)
    assert len(sentences) == 3


def test_split_text_empty_returns_empty_list():
    assert split_text("") == []
    assert split_text("   ") == []


def test_split_text_respects_chunk_size():
    text = " ".join(f"Phrase numéro {i} avec un peu de contenu." for i in range(30))
    chunks = split_text(text, chunk_size_tokens=50, overlap_tokens=10)

    assert len(chunks) > 1
    for chunk in chunks:
        # Tolérance : une phrase seule peut légèrement dépasser si elle est
        # elle-même longue, mais un chunk normal ne doit pas exploser la limite.
        assert count_tokens(chunk) <= 60


def test_split_text_produces_overlap():
    text = " ".join(f"Ceci est la phrase {i}." for i in range(20))
    chunks = split_text(text, chunk_size_tokens=30, overlap_tokens=10)

    assert len(chunks) >= 2
    # Le début du 2e chunk doit contenir au moins une phrase de la fin du 1er
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert first_words & second_words


def test_split_documents_preserves_source_and_chunk_id():
    docs = [{"source": "test.txt", "text": "Phrase A. Phrase B. Phrase C."}]
    chunks = split_documents(docs, chunk_size_tokens=5, overlap_tokens=1)

    assert all(c["source"] == "test.txt" for c in chunks)
    assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert all("n_tokens" in c for c in chunks)


def test_split_text_no_empty_chunks():
    text = "Une seule phrase courte."
    chunks = split_text(text, chunk_size_tokens=100, overlap_tokens=10)
    assert all(chunk.strip() for chunk in chunks)
