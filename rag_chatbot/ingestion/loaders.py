"""Turn files of various formats into LangChain ``Document`` objects."""

from __future__ import annotations

import csv
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm", ".docx"}


class UnsupportedFileType(ValueError):
    pass


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "head"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Re-join words hyphenated across line breaks (common in PDFs).
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text.strip()


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages):
        text = clean_text(page.extract_text() or "")
        if text:
            docs.append(Document(page_content=text, metadata={"page": i + 1}))
    return docs


def _load_docx(path: Path) -> list[Document]:
    try:
        import docx2txt
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedFileType("Install docx2txt to ingest .docx files") from exc
    return [Document(page_content=clean_text(docx2txt.process(str(path))))]


def _load_csv(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    # One document per row keeps each record retrievable on its own.
    return [
        Document(page_content="\n".join(f"{k}: {v}" for k, v in row.items() if v), metadata={"row": i + 1})
        for i, row in enumerate(rows)
    ]


def _load_json(path: Path) -> list[Document]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    return [Document(page_content=json.dumps(item, indent=2, ensure_ascii=False), metadata={"item": i + 1})
            for i, item in enumerate(items)]


def _load_html(path: Path) -> list[Document]:
    parser = _TextExtractor()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    return [Document(page_content=clean_text("".join(parser.parts)))]


def _load_text(path: Path) -> list[Document]:
    return [Document(page_content=clean_text(path.read_text(encoding="utf-8", errors="replace")))]


LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".csv": _load_csv,
    ".json": _load_json,
    ".html": _load_html,
    ".htm": _load_html,
}


def load_file(path: str | Path, display_name: str | None = None) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    docs = LOADERS.get(ext, _load_text)(path)
    name = display_name or path.name
    for d in docs:
        d.metadata.update({"source": name, "file_type": ext.lstrip(".")})
    return [d for d in docs if d.page_content.strip()]
