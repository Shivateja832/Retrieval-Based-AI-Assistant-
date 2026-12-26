import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dimensions: int = int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768"))
    documents_dir: Path = PROJECT_ROOT / "knowledge_base"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chunk_words: int = int(os.getenv("CHUNK_WORDS", "220"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "40"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_cosine_distance: float = float(os.getenv("MAX_COSINE_DISTANCE", "0.35"))
    request_timeout: int = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "120"))

    def __post_init__(self):
        if self.chunk_words <= 0:
            raise ValueError("CHUNK_WORDS must be greater than zero.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_words:
            raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_WORDS.")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be greater than zero.")
        if not 128 <= self.embedding_dimensions <= 3072:
            raise ValueError("GEMINI_EMBEDDING_DIMENSIONS must be between 128 and 3072.")
        if not 0 <= self.max_cosine_distance <= 2:
            raise ValueError("MAX_COSINE_DISTANCE must be between 0 and 2.")


settings = Settings()
