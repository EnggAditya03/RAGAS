from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv(override=True)


REQUIRED_COLUMNS = ("question", "answer", "contexts", "ground_truth")
DEFAULT_ROW_CAP = 5
MAX_ROW_CAP = 25

SUPPORTED_METRICS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
}

METRICS_REQUIRING_GROUND_TRUTH = {"context_precision", "context_recall"}


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    model: str | None = None
    base_url: str | None = None


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def get_openai_embedding_model(default: str = "text-embedding-3-small") -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", default)


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")


def get_ollama_model(default: str = "mistral") -> str:
    return os.getenv("OLLAMA_MODEL", default)


def get_ollama_embedding_model(default: str = "nomic-embed-text") -> str:
    return os.getenv("OLLAMA_EMBEDDING_MODEL", default)


def has_deepseek_key() -> bool:
    return bool(os.getenv("DEEPSEEK_API_KEY"))


def get_deepseek_base_url() -> str:
    return os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")


def get_deepseek_model(default: str = "deepseek-chat") -> str:
    return os.getenv("DEEPSEEK_MODEL", default)
