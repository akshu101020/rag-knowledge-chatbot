import json

import pytest

from rag_chatbot.embeddings import HashingEmbeddings, tokenize
from rag_chatbot.ingestion.loaders import UnsupportedFileType, clean_text, load_file
from rag_chatbot.ingestion.pipeline import Chunker
from rag_chatbot.service import KnowledgeBase

from .conftest import SAMPLE_DOCS


def test_hashing_embeddings_are_deterministic_and_normalised():
    emb = HashingEmbeddings(dim=128)
    a, b = emb.embed_query("vacation days"), emb.embed_query("vacation days")
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9


def test_hashing_embeddings_reflect_lexical_similarity():
    emb = HashingEmbeddings()
    q = emb.embed_query("how many vacation days")
    near = emb.embed_documents(["employees receive 20 vacation days"])[0]
    far = emb.embed_documents(["the database uses postgres replication"])[0]
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=False))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What are the Passwords?") == ["password"]


def test_clean_text_normalises_whitespace_and_hyphenation():
    assert clean_text("hello   world\n\n\n\nfoo-\nbar") == "hello world\n\nfoobar"


def test_load_markdown_sets_metadata():
    docs = load_file(SAMPLE_DOCS / "employee_handbook.md")
    assert docs[0].metadata["source"] == "employee_handbook.md"
    assert docs[0].metadata["file_type"] == "md"


def test_load_csv_one_document_per_row(tmp_path):
    p = tmp_path / "people.csv"
    p.write_text("name,role\nAda,Engineer\nGrace,Admiral\n")
    docs = load_file(p)
    assert len(docs) == 2
    assert "name: Grace" in docs[1].page_content
    assert docs[1].metadata["row"] == 2


def test_load_json_and_html(tmp_path):
    j = tmp_path / "items.json"
    j.write_text(json.dumps([{"a": 1}, {"b": 2}]))
    assert len(load_file(j)) == 2

    h = tmp_path / "page.html"
    h.write_text("<html><head><style>x{}</style></head><body><h1>Title</h1><p>Body text</p><script>bad()</script></body></html>")
    text = load_file(h)[0].page_content
    assert "Title" in text and "Body text" in text
    assert "bad()" not in text and "x{}" not in text


def test_unsupported_extension_raises(tmp_path):
    p = tmp_path / "image.png"
    p.write_bytes(b"\x89PNG")
    with pytest.raises(UnsupportedFileType):
        load_file(p)


def test_markdown_chunks_keep_section_path():
    chunker = Chunker(chunk_size=300, chunk_overlap=30)
    chunks = chunker.split(load_file(SAMPLE_DOCS / "employee_handbook.md"))
    vacation = [c for c in chunks if "20 days of paid vacation" in c.page_content][0]
    assert vacation.metadata["section"] == "Northwind Labs Employee Handbook > Paid Time Off > Vacation"
    assert all(len(c.page_content) <= 300 for c in chunks)


def test_ingest_file_records_manifest(kb):
    res = kb.ingestion.ingest_file(SAMPLE_DOCS / "product_faq.md")
    assert not res.skipped
    assert res.record.num_chunks > 0
    assert kb.index.size == res.record.num_chunks
    assert kb.settings.manifest_path.exists()


def test_reingesting_identical_content_is_skipped(kb):
    first = kb.ingestion.ingest_file(SAMPLE_DOCS / "product_faq.md")
    second = kb.ingestion.ingest_file(SAMPLE_DOCS / "product_faq.md")
    assert second.skipped
    assert second.record.doc_id == first.record.doc_id
    assert kb.index.size == first.record.num_chunks


def test_same_filename_new_content_replaces_old_version(kb, tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("The launch date is in May.")
    old = kb.ingestion.ingest_file(p)
    p.write_text("The launch date moved to September.")
    new = kb.ingestion.ingest_file(p)
    assert [r.doc_id for r in kb.ingestion.list_documents()] == [new.record.doc_id]
    assert kb.ingestion.get(old.record.doc_id) is None


def test_delete_removes_chunks_from_index(loaded_kb):
    before = loaded_kb.index.size
    doc = loaded_kb.ingestion.list_documents()[0]
    assert loaded_kb.ingestion.delete(doc.doc_id)
    assert loaded_kb.index.size == before - doc.num_chunks
    assert not loaded_kb.ingestion.delete(doc.doc_id)


def test_index_and_manifest_persist_across_restarts(loaded_kb, settings):
    size = loaded_kb.index.size
    reopened = KnowledgeBase(settings)
    assert reopened.index.size == size
    assert len(reopened.ingestion.list_documents()) == 3


def test_reset_clears_everything(loaded_kb):
    loaded_kb.ingestion.reset()
    assert loaded_kb.index.size == 0
    assert loaded_kb.ingestion.list_documents() == []
