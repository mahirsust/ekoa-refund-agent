from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rag.models import RetrievalMode

# backend/app/core/config.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """All configuration comes from the environment (or a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    ollama_host: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:3b-instruct"
    # Scores answers in eval runs; a different model family from chat_model.
    judge_model: str = "llama3.1:8b"
    embed_model: str = "bge-m3"
    embed_dim: int = 1024
    llm_provider: Literal["ollama", "fake"] = "ollama"
    collection: str = "ekoa_chunks"
    retrieval_mode: RetrievalMode = "rrf"
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    # HS256 needs at least 32 bytes of key (RFC 7518 §3.2).
    jwt_secret: str = Field(min_length=32)
    jwt_ttl_minutes: int = 480
    eval_reports_dir: Path = REPO_ROOT / "eval" / "reports"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # jwt_secret is read from the environment
