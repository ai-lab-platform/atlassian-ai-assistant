"""
Reranker — cross-encoder re-scoring of retrieved chunks.

Problem with pure vector similarity:
  Cosine similarity measures how close two vectors are in embedding space.
  It is fast but imprecise — it captures semantic similarity but not
  fine-grained relevance to a specific question.

Solution:
  A cross-encoder takes (query, chunk_text) as a pair and produces a
  single relevance score. It reads both together, so it understands
  the relationship between them — not just their individual meanings.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO passage ranking dataset
  - ~85MB, runs on CPU
  - Produces a raw logit score (higher = more relevant)
  - Loaded once as a singleton

Flow:
  retriever fetches top-N candidates (e.g. 20) via cosine similarity
      ↓
  reranker scores each (query, chunk) pair
      ↓
  returns top-K by reranker score (e.g. 5)

The reranker is intentionally decoupled from the vector store.
It only knows about query strings and RetrievedChunk objects.
"""

from typing import List

from sentence_transformers import CrossEncoder

from src.config.settings import RERANKER_MODEL, RERANKER_TOP_K, RERANKER_SCORE_THRESHOLD
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """Singleton cross-encoder reranker."""

    _instance: "Reranker | None" = None

    def __new__(cls) -> "Reranker":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _load(self) -> None:
        if self._model is None:
            logger.info("Loading reranker model: %s", RERANKER_MODEL)
            self._model = CrossEncoder(RERANKER_MODEL)
            logger.info("Reranker model loaded")

    def rerank(
        self,
        query: str,
        chunks: list,
        top_k: int = RERANKER_TOP_K,
        score_threshold: float = RERANKER_SCORE_THRESHOLD,
    ) -> list:
        """
        Re-score and re-sort chunks by cross-encoder relevance.

        Args:
            query:           The user's question.
            chunks:          List of RetrievedChunk objects from the retriever.
            top_k:           Maximum chunks to return after reranking.
            score_threshold: Minimum cross-encoder logit to keep a chunk.
                             Chunks below this score are dropped even if
                             they would fall within top_k.
                             Default -1.0 (from settings) means no filtering.

        Returns:
            Up to top_k chunks sorted by descending reranker score,
            with chunks below score_threshold removed.
        """
        if not chunks:
            return chunks

        self._load()

        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)

        # Replace cosine score with cross-encoder logit
        for chunk, score in zip(chunks, raw_scores):
            chunk.score = round(float(score), 4)

        reranked = sorted(chunks, key=lambda c: c.score, reverse=True)

        # Apply score threshold — drop chunks that are not relevant enough
        if score_threshold > -1.0:
            before = len(reranked)
            reranked = [c for c in reranked if c.score >= score_threshold]
            dropped = before - len(reranked)
            if dropped:
                logger.info(
                    "Reranker threshold %.2f dropped %d/%d chunks",
                    score_threshold, dropped, before,
                )

        result = reranked[:top_k]

        logger.info(
            "Reranking complete: %d candidates -> %d returned | scores: %s",
            len(chunks),
            len(result),
            [c.score for c in result],
        )
        return result


# Module-level singleton
reranker = Reranker()
