import json

import pytest
from fastapi.testclient import TestClient

from rag_chatbot.api import create_app

from .conftest import SAMPLE_DOCS


@pytest.fixture
def client(kb):
    return TestClient(create_app(kb))


def _upload(client, *names):
    files = [("files", (n, (SAMPLE_DOCS / n).read_bytes(), "text/plain")) for n in names]
    return client.post("/api/documents", files=files)


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "extractive"
    assert body["chunks"] == 0


def test_upload_list_delete(client):
    r = _upload(client, "employee_handbook.md", "product_faq.md")
    assert r.status_code == 201
    assert len(r.json()["documents"]) == 2

    docs = client.get("/api/documents").json()
    assert {d["filename"] for d in docs} == {"employee_handbook.md", "product_faq.md"}
    assert "chunk_ids" not in docs[0]

    assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 204
    assert len(client.get("/api/documents").json()) == 1
    assert client.delete("/api/documents/missing").status_code == 404


def test_duplicate_upload_is_skipped(client):
    _upload(client, "product_faq.md")
    r = _upload(client, "product_faq.md")
    assert r.json()["documents"][0]["skipped"] is True
    assert len(client.get("/api/documents").json()) == 1


def test_unsupported_upload_rejected(client):
    r = client.post("/api/documents", files=[("files", ("a.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 422


def test_chat_returns_answer_and_sources(client):
    _upload(client, "it_security_policy.txt")
    r = client.post("/api/chat", json={"question": "How quickly must incidents be reported?"})
    body = r.json()
    assert "1 hour" in body["answer"]
    assert body["sources"][0]["source"] == "it_security_policy.txt"
    assert body["session_id"]

    follow = client.post("/api/chat", json={"question": "who reviews access?", "session_id": body["session_id"]})
    assert follow.json()["session_id"] == body["session_id"]


def test_chat_validation(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


def test_chat_stream_sse(client):
    _upload(client, "product_faq.md")
    with client.stream("POST", "/api/chat/stream", json={"question": "How much does the Growth plan cost?"}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "session" and types[1] == "sources" and types[-1] == "done"
    assert "$199" in "".join(e.get("content", "") for e in events)


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Knowledge Base" in r.text
