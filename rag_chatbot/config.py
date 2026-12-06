from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All knobs for the RAG pipeline. Override with environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # Providers
    llm_provider: Literal["openai", "ollama", "extractive"] = "extractive"
    embedding_provider: Literal["openai", "ollama", "huggingface", "hashing"] = "hashing"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_embedding_model: str = "nomic-embed-text"
    huggingface_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    temperature: float = 0.1

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    top_k: int = 4
    fetch_k: int = 20  # candidates considered by MMR
    use_mmr: bool = True
    mmr_lambda: float = 0.6  # 1 = pure relevance, 0 = pure diversity
    score_threshold: float = 0.0  # drop chunks below this relevance (0..1)

    # Conversation
    max_history_turns: int = 6

    # Storage
    data_dir: Path = Path("data")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "faiss_index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
