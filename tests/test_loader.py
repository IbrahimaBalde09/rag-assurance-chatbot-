from pathlib import Path

from ingestion.loader import load_txt_documents


def test_load_txt_documents(tmp_path: Path):
    (tmp_path / "a.txt").write_text("Contenu A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Contenu B", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("Not a txt file", encoding="utf-8")

    docs = load_txt_documents(tmp_path)
    sources = {d["source"] for d in docs}

    assert sources == {"a.txt", "b.txt"}
    assert all(d["text"] for d in docs)


def test_load_txt_documents_normalizes_line_endings(tmp_path: Path):
    (tmp_path / "crlf.txt").write_bytes(b"Line one\r\nLine two\r\n")
    docs = load_txt_documents(tmp_path)
    assert "\r" not in docs[0]["text"]


def test_load_txt_documents_empty_folder(tmp_path: Path):
    assert load_txt_documents(tmp_path) == []
