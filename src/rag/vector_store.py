"""
Vector Store — ChromaDB wrapper.

Responsibilities:
  - Create / connect to a persistent ChromaDB collection
  - Upsert chunks (text + embedding + metadata)
  - Cosine similarity search returning top-K results

All ChromaDB specifics are contained here. No other module imports chromadb.
"""

from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings

from src.config.settings import CHROMA_PATH, CHROMA_COLLECTION
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """Persistent ChromaDB vector store with cosine similarity search."""

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready — collection '%s' at %s (documents: %d)",
            CHROMA_COLLECTION, CHROMA_PATH, self._collection.count(),
        )

    def upsert(
        self,
        chunk_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """
        Upsert chunks into ChromaDB.
        Uses upsert (not add) so re-running ingestion is idempotent.
        """
        # ChromaDB metadata values must be str | int | float | bool
        sanitised = [_sanitise_metadata(m) for m in metadatas]

        self._collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=sanitised,
        )
        logger.info("Upserted %d chunks into collection '%s'", len(chunk_ids), CHROMA_COLLECTION)

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int,
    ) -> Dict[str, Any]:
        """
        Run cosine similarity search.

        Returns the raw ChromaDB query result dict with keys:
          ids, documents, metadatas, distances
        """
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return results

    def get_by_metadata_filter(self, where: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fetch all chunks matching an arbitrary ChromaDB metadata filter.
        Used for assignee, status, project, author, and source queries.
        Returns the same dict shape as similarity_search for uniform parsing.
        """
        results = self._collection.get(
            where=where,
            include=["documents", "metadatas"],
        )
        return {
            "ids":       [results.get("ids", [])],
            "documents": [results.get("documents", [])],
            "metadatas": [results.get("metadatas", [])],
            "distances": [[0.0] * len(results.get("ids", []))],
        }

    def get_by_page_id(self, page_id: str) -> Dict[str, Any]:
        """
        Fetch all chunks for a specific page_id using a metadata filter.
        Used as an exact-match fallback when semantic search scores are too low.
        Returns the same dict shape as similarity_search for uniform parsing.
        """
        results = self._collection.get(
            where={"page_id": {"$eq": page_id}},
            include=["documents", "metadatas"],
        )
        # Wrap in the same [0] list shape as similarity_search so _parse_results works
        return {
            "ids":       [results.get("ids", [])],
            "documents": [results.get("documents", [])],
            "metadatas": [results.get("metadatas", [])],
            "distances": [[0.0] * len(results.get("ids", []))],  # exact match = distance 0
        }

    def count(self) -> int:
        """Return total number of chunks stored."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection. Use with caution."""
        self._client.delete_collection(CHROMA_COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Collection '%s' has been reset.", CHROMA_COLLECTION)


def _sanitise_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    ChromaDB only accepts str | int | float | bool metadata values.
    Convert anything else to string and drop None values.
    """
    return {
        k: v if isinstance(v, (str, int, float, bool)) else str(v)
        for k, v in metadata.items()
        if v is not None
    }


# Module-level singleton
vector_store = VectorStore()
