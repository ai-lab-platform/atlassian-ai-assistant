"""
Retriever — routes queries to the correct retrieval strategy.

Flow:

  User Query
      |
      v
  QueryClassifier  (src/rag/query_classifier.py)
      |
      |-- ID_QUERY
      |       Exact page_id lookup per detected ID
      |       Returns all chunks for those documents
      |
      |-- METADATA_QUERY
      |       EntityResolver resolves raw values to ChromaDB values
      |       If any person field (assignee/author) cannot be resolved:
      |           Return [] immediately — NO fallback to semantic search
      |       If all fields resolved:
      |           ChromaDB metadata filter
      |           Return matching chunks
      |
      |-- SEMANTIC_QUERY
      |       Embed query -> ChromaDB top-N candidates
      |       Similarity threshold filter
      |       Cross-encoder reranker -> top-K
      |
      |-- UNKNOWN_QUERY
              Return [] immediately

No hardcoded name-to-email mappings.
No silent fallback from metadata to semantic search.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.config.settings import (
    RAG_TOP_K, RAG_CANDIDATE_POOL, SIMILARITY_THRESHOLD,
    RERANKER_ENABLED, RERANKER_TOP_K,
)
from src.rag.embedder import embedder
from src.rag.vector_store import vector_store
from src.rag.reranker import reranker
from src.rag.query_classifier import classify, IntentType
from src.rag.entity_resolver import entity_resolver, _PERSON_FIELDS
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A single chunk returned from the vector store with its metadata."""
    chunk_id:  str
    text:      str
    score:     float
    source:    str
    page_id:   str
    title:     str
    url:       str
    timestamp: str
    metadata:  dict


def retrieve(query: str, top_k: int = RAG_TOP_K) -> List[RetrievedChunk]:
    """
    Classify the query and route to the appropriate retrieval strategy.

    Args:
        query:  User's natural-language question.
        top_k:  Maximum chunks to return (used for semantic search).

    Returns:
        List of RetrievedChunk objects, empty list if nothing found.
    """
    logger.info("Retrieving top-%d chunks for query: %.80s...", top_k, query)

    intent = classify(query)

    # ── Strategy A: ID exact match ─────────────────────────────────────────
    if intent.intent == IntentType.ID_QUERY:
        logger.info("Strategy A — ID query: %s", intent.ids)
        chunks: List[RetrievedChunk] = []
        for page_id in intent.ids:
            raw = vector_store.get_by_page_id(page_id)
            chunks.extend(_parse_results(raw))
        chunks.sort(key=lambda c: c.score, reverse=True)
        logger.info("Retrieved %d chunks via exact ID match", len(chunks))
        return chunks

    # ── Strategy B: Metadata filter ────────────────────────────────────────
    if intent.intent == IntentType.METADATA_QUERY:
        logger.info("Strategy B — Metadata query: raw filters=%s", intent.filters)

        where_clause = _build_where_clause(intent.filters)

        if where_clause is None:
            # Entity resolution failed for a person field — hard stop, no fallback
            logger.info(
                "Strategy B — entity resolution failed, returning empty result"
            )
            return []

        logger.info("Strategy B — resolved where clause: %s", where_clause)
        raw = vector_store.get_by_metadata_filter(where_clause)
        chunks = _deduplicate_by_page_id(_parse_results(raw))
        chunks.sort(key=lambda c: c.score, reverse=True)
        logger.info("Retrieved %d chunks via metadata filter", len(chunks))
        return chunks

    # ── Strategy C: Semantic search + reranking ────────────────────────────
    if intent.intent == IntentType.SEMANTIC_QUERY:
        candidate_pool = RAG_CANDIDATE_POOL if RERANKER_ENABLED else top_k
        query_embedding = embedder.embed_query(query)
        raw = vector_store.similarity_search(query_embedding, top_k=candidate_pool)
        chunks = _parse_results(raw)

        before = len(chunks)
        chunks = [c for c in chunks if c.score >= SIMILARITY_THRESHOLD]
        if before != len(chunks):
            logger.info(
                "Filtered %d chunks below threshold (%.2f) — %d remaining",
                before - len(chunks), SIMILARITY_THRESHOLD, len(chunks),
            )
        logger.info(
            "Retrieved %d candidates via semantic search (pool=%d, threshold=%.2f)",
            len(chunks), candidate_pool, SIMILARITY_THRESHOLD,
        )

        if RERANKER_ENABLED and chunks:
            chunks = reranker.rerank(query, chunks, top_k=RERANKER_TOP_K)
            logger.info("Reranked to top-%d chunks", len(chunks))
        else:
            chunks = chunks[:top_k]

        return chunks

    # ── Strategy D: Unknown query ──────────────────────────────────────────
    logger.info("Strategy D — UNKNOWN_QUERY, returning empty result")
    return []


# ── Private helpers ────────────────────────────────────────────────────────

def _build_where_clause(
    filters: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    """
    Resolve raw filter values to ChromaDB-queryable values and build
    a where-clause dict.

    Returns:
        A ChromaDB where-clause dict if all fields resolved successfully.
        None if any person field (assignee/author/reporter) could not be
        resolved — signals the retriever to return empty, not fall back.
    """
    resolved: Dict[str, str] = {}

    for field, raw_value in filters.items():
        value = entity_resolver.resolve(field, raw_value)

        if value is None:
            if field in _PERSON_FIELDS:
                # Person not found in the system — hard stop
                logger.info(
                    "Entity resolution failed for person field '%s' = '%s'",
                    field, raw_value,
                )
                return None
            else:
                # Enum field not resolved — skip this filter rather than blocking
                logger.info(
                    "Entity resolution failed for enum field '%s' = '%s', skipping",
                    field, raw_value,
                )
                continue

        resolved[field] = value

    if not resolved:
        return None

    # When issue_type is in the filter, scope to jira source only.
    # Confluence chunks have no issue_type field; including them in an $and
    # query causes ChromaDB to return 0 results for those documents.
    if "issue_type" in resolved and "source" not in resolved:
        resolved["source"] = "jira"

    if len(resolved) == 1:
        field, value = next(iter(resolved.items()))
        return {field: {"$eq": value}}

    # Multiple filters — use ChromaDB $and
    return {"$and": [{f: {"$eq": v}} for f, v in resolved.items()]}


def _deduplicate_by_page_id(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Keep only the first chunk per page_id to avoid duplicate documents."""
    seen: set = set()
    result: List[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.page_id not in seen:
            seen.add(chunk.page_id)
            result.append(chunk)
    return result


def _parse_results(raw: dict) -> List[RetrievedChunk]:
    """
    Map a raw ChromaDB result dict into RetrievedChunk objects.
    Works for similarity_search, get_by_page_id, and get_by_metadata_filter
    since all three return the same dict shape.
    """
    ids:       List[str]   = raw.get("ids",       [[]])[0]
    texts:     List[str]   = raw.get("documents", [[]])[0]
    metadatas: List[dict]  = raw.get("metadatas", [[]])[0]
    distances: List[float] = raw.get("distances", [[]])[0]

    chunks: List[RetrievedChunk] = []
    for chunk_id, text, meta, distance in zip(ids, texts, metadatas, distances):
        score = round(1.0 - (distance / 2.0), 4)
        chunks.append(RetrievedChunk(
            chunk_id=chunk_id,
            text=text,
            score=score,
            source=meta.get("source", ""),
            page_id=meta.get("page_id", ""),
            title=meta.get("title", ""),
            url=meta.get("url", ""),
            timestamp=meta.get("timestamp", ""),
            metadata=meta,
        ))

    chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks
