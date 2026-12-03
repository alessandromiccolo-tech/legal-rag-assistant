"""Settings, overridable through environment variables (prefix LEGAL_RAG_)."""

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_FILE = ROOT / "eval" / "thresholds.json"


def _default_thresholds() -> dict[str, float]:
    """Calibrated relevance thresholds (written by `legal-rag eval --calibrate`), if present."""
    if THRESHOLDS_FILE.exists():
        return {
            k: float(v) for k, v in json.loads(THRESHOLDS_FILE.read_text())["thresholds"].items()
        }
    return {}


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
    context_k: int = 6  # chunks handed to the LLM as numbered sources
    candidate_k: int = 50  # per-retriever depth that feeds fusion
    rerank_top: int = 30  # how many fused candidates the reranker re-scores
    embed_batch_size: int = 16
    # Relevance thresholds per retrieval mode. Empty = disabled. They are calibrated on the
    # eval set's unanswerable questions (M5); no value is guessed here.
    thresholds: dict[str, float] = Field(default_factory=_default_thresholds)
    judge_model: str = "qwen3:8b"  # LLM-as-judge for the eval (see eval/RESULTS.md for bias)


def get_settings() -> Settings:
    return Settings()
