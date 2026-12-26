import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
    embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    documents_dir: Path = PROJECT_ROOT / "knowledge_base"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chunk_words: int = int(os.getenv("CHUNK_WORDS", "220"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "40"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_cosine_distance: float = float(os.getenv("MAX_COSINE_DISTANCE", "0.65"))
    request_timeout: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

    def __post_init__(self):
        if self.chunk_words <= 0:
            raise ValueError("CHUNK_WORDS must be greater than zero.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_words:
            raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_WORDS.")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be greater than zero.")
        if not 0 <= self.max_cosine_distance <= 2:
            raise ValueError("MAX_COSINE_DISTANCE must be between 0 and 2.")


settings = Settings()
