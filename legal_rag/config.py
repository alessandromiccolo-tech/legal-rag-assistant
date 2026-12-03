"""Settings, overridable through environment variables (prefix LEGAL_RAG_)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEGAL_RAG_", env_file=".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "data" / "index"
    acl_file: Path = ROOT / "acl.yaml"
    audit_log: Path = ROOT / "logs" / "audit.jsonl"

    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    llm_provider: str = "ollama"  # ollama | anthropic | openai
    llm_model: str = "qwen3:8b"
    ollama_url: str = "http://localhost:11434"
    llm_timeout_s: float = 120.0
    llm_retries: int = 3

    rrf_k: int = 60
    top_k: int = 10


def get_settings() -> Settings:
    return Settings()
