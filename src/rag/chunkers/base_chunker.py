"""
Base Chunker — abstract interface all source-specific chunkers must implement.

Every chunker receives a Document and returns a list of chunk Documents.
Each chunk must:
  - Inherit all parent metadata
  - Add a unique chunk_id
  - Add a section field describing which part of the document it came from
  - Meet the minimum content length threshold (skip empty/trivial chunks)
"""

from abc import ABC, abstractmethod
from typing import List

from src.rag.loader import Document

# Chunks shorter than this are merged with the next chunk or discarded
MIN_CHUNK_LENGTH: int = 80


class BaseChunker(ABC):
    """Abstract base class for all document chunkers."""

    @abstractmethod
    def chunk(self, doc: Document) -> List[Document]:
        """
        Split a single Document into a list of chunk Documents.

        Args:
            doc: Source document from the loader.

        Returns:
            List of chunk Documents, each with enriched metadata.
        """

    def _make_chunk(
        self,
        text: str,
        parent_metadata: dict,
        chunk_id: str,
        section: str,
        chunk_index: int,
        total_chunks: int,
    ) -> Document:
        """
        Build a single chunk Document with full metadata inheritance.
        Centralised here so all chunkers produce a consistent schema.
        """
        return Document(
            page_content=text.strip(),
            metadata={
                **parent_metadata,
                "chunk_id":     chunk_id,
                "section":      section,
                "chunk_index":  chunk_index,
                "total_chunks": total_chunks,
            },
        )
