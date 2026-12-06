"""Document ingestion: load -> clean -> chunk -> de-duplicate -> embed -> index.

A JSON manifest records every ingested document and its chunk IDs so documents can be
listed, re-ingested idempotently (via content hash) and deleted from the FAISS index.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from rag_chatbot.config import Settings
from rag_chatbot.ingestion.loaders import load_file
from rag_chatbot.vectorstore import VectorIndex


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    content_hash: str
    file_type: str
    num_chunks: int
    num_characters: int
    ingested_at: str
    chunk_ids: list[str] = field(default_factory=list)

    def public(self) -> dict:
        data = asdict(self)
        data.pop("chunk_ids")
        return data


@dataclass
class IngestResult:
    record: DocumentRecord
    skipped: bool  # True when identical content was already indexed


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            add_start_index=True,
        )
        self.md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
        )

    def split(self, docs: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for doc in docs:
            if doc.metadata.get("file_type") in {"md", "markdown"}:
                # Split by headings first so chunks don't straddle sections, and keep the
                # heading path as metadata (useful context for the LLM and for citations).
                sections = self.md_splitter.split_text(doc.page_content)
                for s in sections:
                    s.metadata = {**doc.metadata, **s.metadata}
                    s.metadata["section"] = " > ".join(s.metadata[h] for h in ("h1", "h2", "h3") if h in s.metadata)
                chunks.extend(self.splitter.split_documents(sections))
            else:
                chunks.extend(self.splitter.split_documents([doc]))
        return chunks


class IngestionPipeline:
    def __init__(self, settings: Settings, index: VectorIndex):
        self.settings = settings
        self.index = index
        self.chunker = Chunker(settings.chunk_size, settings.chunk_overlap)
        self._lock = threading.Lock()
        self._records: dict[str, DocumentRecord] = self._load_manifest()

    # ----------------------------------------------------------------- manifest
    def _load_manifest(self) -> dict[str, DocumentRecord]:
        path = self.settings.manifest_path
        if not path.exists():
            return {}
        raw = json.loads(path.read_text())
        return {r["doc_id"]: DocumentRecord(**r) for r in raw}

    def _save_manifest(self) -> None:
        path = self.settings.manifest_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(r) for r in self._records.values()], indent=2))

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(self._records.values(), key=lambda r: r.ingested_at, reverse=True)

    def get(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    # ----------------------------------------------------------------- operations
    def ingest_file(self, path: str | Path, display_name: str | None = None) -> IngestResult:
        path = Path(path)
        name = display_name or path.name
        content_hash = file_hash(path)

        with self._lock:
            for rec in self._records.values():
                if rec.content_hash == content_hash:
                    return IngestResult(rec, skipped=True)
            # Same filename but new content: replace the old version.
            for rec in list(self._records.values()):
                if rec.filename == name:
                    self._delete_locked(rec.doc_id)

            docs = load_file(path, display_name=name)
            if not docs:
                raise ValueError(f"No extractable text found in {name}")

            doc_id = uuid.uuid4().hex[:12]
            chunks = self.chunker.split(docs)
            ids = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}-{i:04d}"
                chunk.metadata.update({"doc_id": doc_id, "chunk_id": chunk_id, "chunk_index": i})
                ids.append(chunk_id)
            self.index.add(chunks, ids)

            record = DocumentRecord(
                doc_id=doc_id,
                filename=name,
                content_hash=content_hash,
                file_type=path.suffix.lower().lstrip("."),
                num_chunks=len(chunks),
                num_characters=sum(len(d.page_content) for d in docs),
                ingested_at=datetime.now(UTC).isoformat(),
                chunk_ids=ids,
            )
            self._records[doc_id] = record
            self._save_manifest()
            return IngestResult(record, skipped=False)

    def ingest_directory(self, directory: str | Path) -> list[IngestResult]:
        from rag_chatbot.ingestion.loaders import SUPPORTED_EXTENSIONS

        results = []
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(path))
        return results

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            return self._delete_locked(doc_id)

    def _delete_locked(self, doc_id: str) -> bool:
        rec = self._records.pop(doc_id, None)
        if rec is None:
            return False
        self.index.delete(rec.chunk_ids)
        self._save_manifest()
        return True

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self.index.clear()
            self._save_manifest()
