"""
Embedder — wraps sentence-transformers/all-MiniLM-L6-v2.

The model is loaded once at module import time (singleton pattern) to avoid
reloading on every call. Exposes:
  - embed_documents(texts)  → List[List[float]]  (batch, for ingestion)
  - embed_query(text)       → List[float]         (single, for query pipeline)
"""

from typing import List

from sentence_transformers import SentenceTransformer

from src.config.settings import EMBEDDING_MODEL
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """Singleton embedding model wrapper."""

    _instance: "Embedder | None" = None

    def __new__(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _load(self) -> None:
        if self._model is None:
            logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
            self._model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info("Embedding model loaded (dim=%d)", self._model.get_embedding_dimension())

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts. Used during ingestion."""
        self._load()
        vectors = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string. Used during retrieval."""
        self._load()
        vector = self._model.encode([text], show_progress_bar=False, convert_to_numpy=True)
        return vector[0].tolist()


# Module-level singleton — import this directly
embedder = Embedder()
