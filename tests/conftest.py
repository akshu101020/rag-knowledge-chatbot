from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_chatbot.config import Settings
from rag_chatbot.service import KnowledgeBase

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", llm_provider="extractive", embedding_provider="hashing",
                    chunk_size=500, chunk_overlap=50)


@pytest.fixture
def kb(settings):
    return KnowledgeBase(settings)


@pytest.fixture
def loaded_kb(kb):
    kb.ingestion.ingest_directory(SAMPLE_DOCS)
    return kb


@pytest.fixture
def fake_llm():
    return FakeListChatModel(responses=["New employees get 20 vacation days [1]."] * 10)
