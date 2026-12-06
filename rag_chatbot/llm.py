"""Chat model factory. Returns ``None`` for the offline ``extractive`` mode."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from rag_chatbot.config import Settings


def get_llm(settings: Settings) -> BaseChatModel | None:
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, temperature=settings.temperature, api_key=settings.openai_api_key)
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=settings.temperature)
    return None
