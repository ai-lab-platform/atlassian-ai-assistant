"""
Ingestion Pipeline Orchestrator.

Wires together: Loader → Chunker → Embedder → VectorStore

Entry points:
  run_ingestion()          — ingest all sources (Confluence + Jira)
  ingest_documents(docs)   — ingest a pre-loaded list of Documents (reusable)

Returns an IngestionResult with counts and any errors encountered.
"""

from dataclasses import dataclass, field
from typing import List

from src.rag.loader import Document, load_all_documents
from src.rag.chunker import chunk_documents
from src.rag.embedder import embedder
from src.rag.vector_store import vector_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

_BATCH_SIZE = 64  # embed and upsert in batches to manage memory


@dataclass
class IngestionResult:
    documents_loaded: int = 0
    chunks_created: int = 0
    chunks_upserted: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


def ingest_documents(documents: List[Document]) -> IngestionResult:
    """
    Run the ingestion pipeline on a provided list of Documents.

    Steps:
      1. Chunk documents
      2. Embed chunks in batches
      3. Upsert into ChromaDB
    """
    result = IngestionResult(documents_loaded=len(documents))

    try:
        chunks = chunk_documents(documents)
        result.chunks_created = len(chunks)

        # Process in batches
        for batch_start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[batch_start: batch_start + _BATCH_SIZE]

            texts = [c.page_content for c in batch]
            ids = [c.metadata["chunk_id"] for c in batch]
            metadatas = [c.metadata for c in batch]

            embeddings = embedder.embed_documents(texts)

            vector_store.upsert(
                chunk_ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            result.chunks_upserted += len(batch)
            logger.info(
                "Ingestion progress: %d / %d chunks upserted",
                result.chunks_upserted, result.chunks_created,
            )

    except Exception as exc:
        error_msg = f"Ingestion failed: {exc}"
        logger.error(error_msg, exc_info=True)
        result.errors.append(error_msg)

    logger.info(
        "Ingestion complete — docs=%d, chunks=%d, upserted=%d, errors=%d",
        result.documents_loaded,
        result.chunks_created,
        result.chunks_upserted,
        len(result.errors),
    )
    return result


def run_ingestion() -> IngestionResult:
    """
    Full ingestion: load all sources (Confluence + Jira) and ingest.
    Called by the API endpoint and the CLI script.
    """
    logger.info("Starting full ingestion pipeline...")
    documents = load_all_documents()
    return ingest_documents(documents)


if __name__ == "__main__":
    result = run_ingestion()
    print(f"\nIngestion complete")
    print(f"  Documents loaded : {result.documents_loaded}")
    print(f"  Chunks created   : {result.chunks_created}")
    print(f"  Chunks upserted  : {result.chunks_upserted}")
    print(f"  Success          : {result.success}")
    if result.errors:
        print(f"  Errors           : {result.errors}")
