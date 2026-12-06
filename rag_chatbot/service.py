"""Wires settings, embeddings, index, ingestion and the query chain together."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict

from langchain_core.language_models import BaseChatModel

from rag_chatbot.chain import RAGChain, RAGResponse
from rag_chatbot.config import Settings, get_settings
from rag_chatbot.embeddings import get_embeddings
from rag_chatbot.ingestion.pipeline import IngestionPipeline
from rag_chatbot.llm import get_llm
from rag_chatbot.vectorstore import VectorIndex


class SessionStore:
    """In-memory conversation history, bounded (LRU) by number of sessions."""

    def __init__(self, max_sessions: int = 1000):
        self._data: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    def get(self, session_id: str) -> list[tuple[str, str]]:
        with self._lock:
            if session_id in self._data:
                self._data.move_to_end(session_id)
            return list(self._data.get(session_id, []))

    def append(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            self._data.setdefault(session_id, []).append((question, answer))
            self._data.move_to_end(session_id)
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)


class KnowledgeBase:
    def __init__(self, settings: Settings | None = None, llm: BaseChatModel | None = None, use_llm_factory: bool = True):
        self.settings = settings or get_settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.index = VectorIndex(get_embeddings(self.settings), self.settings.index_dir)
        self.ingestion = IngestionPipeline(self.settings, self.index)
        if llm is None and use_llm_factory:
            llm = get_llm(self.settings)
        self.chain = RAGChain(self.settings, self.index, llm)
        self.sessions = SessionStore()

    def ask(self, question: str, session_id: str | None = None) -> tuple[str, RAGResponse]:
        session_id = session_id or uuid.uuid4().hex
        response = self.chain.ask(question, self.sessions.get(session_id))
        self.sessions.append(session_id, question, response.answer)
        return session_id, response
