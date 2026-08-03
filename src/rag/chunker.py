"""
Chunker Dispatcher — routes each Document to the appropriate source-specific
chunker based on its metadata source field.

Routing:
  source = "jira"       → JiraChunker       (section-aware)
  source = "confluence" → ConfluenceChunker  (heading-aware)
  source = anything else → GenericChunker    (recursive character split)

The public interface chunk_documents(List[Document]) -> List[Document]
is unchanged — ingestion.py requires zero modifications.
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.rag.loader import Document
from src.rag.chunkers.jira_chunker import JiraChunker
from src.rag.chunkers.confluence_chunker import ConfluenceChunker
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Source-specific chunker singletons
_jira_chunker = JiraChunker()
_confluence_chunker = ConfluenceChunker()

# Generic fallback for unknown sources
_generic_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Dispatch each Document to its source-specific chunker.

    Returns a flat list of chunk Documents, each with:
      - Full parent metadata inherited
      - chunk_id, section, chunk_index, total_chunks added
    """
    all_chunks: List[Document] = []
    jira_count = confluence_count = generic_count = 0

    for doc in documents:
        source = doc.metadata.get("source", "")

        if source == "jira":
            chunks = _jira_chunker.chunk(doc)
            jira_count += len(chunks)
        elif source == "confluence":
            chunks = _confluence_chunker.chunk(doc)
            confluence_count += len(chunks)
        else:
            chunks = _chunk_generic(doc)
            generic_count += len(chunks)

        all_chunks.extend(chunks)

    logger.info(
        "Chunking complete — total=%d (jira=%d, confluence=%d, generic=%d)",
        len(all_chunks), jira_count, confluence_count, generic_count,
    )
    return all_chunks


def _chunk_generic(doc: Document) -> List[Document]:
    """Fallback chunker for unknown source types."""
    page_id = doc.metadata.get("page_id", "unknown")
    split_texts = _generic_splitter.split_text(doc.page_content)
    chunks = []
    for idx, text in enumerate(split_texts):
        chunks.append(Document(
            page_content=text.strip(),
            metadata={
                **doc.metadata,
                "chunk_id":     f"{page_id}_chunk_{idx}",
                "section":      "content",
                "chunk_index":  idx,
                "total_chunks": len(split_texts),
            },
        ))
    return chunks
