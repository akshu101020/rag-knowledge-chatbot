"""FastAPI app: document management, chat (JSON and Server-Sent Events) and the web UI."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_chatbot import __version__
from rag_chatbot.ingestion.loaders import SUPPORTED_EXTENSIONS, UnsupportedFileType
from rag_chatbot.service import KnowledgeBase

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


def create_app(kb: KnowledgeBase | None = None) -> FastAPI:
    app = FastAPI(title="RAG Knowledge Base Chatbot", version=__version__)
    app.state.kb = kb

    def get_kb(request: Request) -> KnowledgeBase:
        if request.app.state.kb is None:
            request.app.state.kb = KnowledgeBase()
        return request.app.state.kb

    @app.get("/api/health")
    def health(request: Request):
        k = get_kb(request)
        return {
            "status": "ok",
            "mode": k.chain.mode,
            "llm_provider": k.settings.llm_provider,
            "embedding_provider": k.settings.embedding_provider,
            "documents": len(k.ingestion.list_documents()),
            "chunks": k.index.size,
        }

    @app.post("/api/documents", status_code=201)
    async def upload(request: Request, files: list[UploadFile] = File(...)):
        k = get_kb(request)
        results, errors = [], []
        for upload in files:
            name = Path(upload.filename or "upload").name
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                errors.append({"filename": name, "error": "Unsupported file type"})
                continue
            content = await upload.read()
            if len(content) > MAX_UPLOAD_BYTES:
                errors.append({"filename": name, "error": "File exceeds 25 MB"})
                continue
            k.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix, dir=k.settings.uploads_dir) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)
            try:
                res = k.ingestion.ingest_file(tmp_path, display_name=name)
                final = k.settings.uploads_dir / f"{res.record.doc_id}{Path(name).suffix.lower()}"
                if res.skipped:
                    tmp_path.unlink(missing_ok=True)
                else:
                    shutil.move(tmp_path, final)
                results.append({**res.record.public(), "skipped": res.skipped})
            except (UnsupportedFileType, ValueError) as exc:
                tmp_path.unlink(missing_ok=True)
                errors.append({"filename": name, "error": str(exc)})
        if not results and errors:
            raise HTTPException(422, detail=errors)
        return {"documents": results, "errors": errors}

    @app.get("/api/documents")
    def list_documents(request: Request):
        return [r.public() for r in get_kb(request).ingestion.list_documents()]

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, request: Request):
        k = get_kb(request)
        if not k.ingestion.delete(doc_id):
            raise HTTPException(404, "Document not found")
        for f in k.settings.uploads_dir.glob(f"{doc_id}.*"):
            f.unlink(missing_ok=True)

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        session_id, resp = get_kb(request).ask(body.question, body.session_id)
        return {
            "session_id": session_id,
            "answer": resp.answer,
            "standalone_question": resp.standalone_question,
            "sources": [asdict(s) for s in resp.sources],
        }

    @app.post("/api/chat/stream")
    def chat_stream(body: ChatRequest, request: Request):
        k = get_kb(request)
        session_id = body.session_id or uuid.uuid4().hex
        history = k.sessions.get(session_id)

        def events():
            answer = []
            yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
            try:
                for event in k.chain.stream(body.question, history):
                    if event["type"] == "token":
                        answer.append(event["content"])
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as exc:  # surface LLM/provider errors to the UI
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
                return
            k.sessions.append(session_id, body.question, "".join(answer))

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def clear_session(session_id: str, request: Request):
        get_kb(request).sessions.clear(session_id)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
