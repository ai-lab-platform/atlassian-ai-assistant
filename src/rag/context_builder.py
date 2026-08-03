"""
Context Builder — assembles retrieved chunks into a structured QueryContext.

Responsibilities:
  - Accept the user question and FreshnessResult list
  - Build a ranked, deduplicated list of ContextChunk objects
  - Extract source citations (unique page_id + url pairs)
  - Expose stale chunk MCP refresh requests for the MCP layer
  - Return a single QueryContext that is the complete input to the LLM

The LLM layer (llm/groq_client.py) consumes QueryContext directly.
It never needs to know about ChromaDB, embeddings, or freshness logic.
"""

from dataclasses import dataclass, field
from typing import List

from src.rag.freshness import FreshnessResult, MCPRefreshRequest
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Citation:
    """A single source citation derived from a retrieved chunk."""
    source: str       # "confluence" | "jira"
    page_id: str
    title: str
    url: str


@dataclass
class ContextChunk:
    """A single chunk as it appears inside the assembled context."""
    chunk_id: str
    text: str
    score: float
    is_fresh: bool
    age_hours: float
    citation: Citation


@dataclass
class QueryContext:
    """
    Complete context object passed to the LLM layer.

    Fields:
        question          : original user query
        chunks            : ranked list of ContextChunk objects
        citations         : deduplicated source list for response attribution
        stale_requests    : MCP refresh requests for stale chunks (consumed by mcp/client.py)
        total_chunks      : number of chunks included
        has_stale_chunks  : True if any chunk exceeded the TTL
    """
    question: str
    chunks: List[ContextChunk]
    citations: List[Citation]
    stale_requests: List[MCPRefreshRequest]
    total_chunks: int
    has_stale_chunks: bool

    def context_text(self) -> str:
        """
        Render all chunk texts as a single formatted string.
        Convenience method for prompt construction in the LLM layer.
        """
        parts: List[str] = []
        for i, chunk in enumerate(self.chunks, start=1):
            freshness_tag = "FRESH" if chunk.is_fresh else "STALE"
            parts.append(
                f"[{i}] Source: {chunk.citation.title} ({chunk.citation.source.upper()}) "
                f"| Score: {chunk.score:.4f} | {freshness_tag}\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)


def build_context(question: str, freshness_results: List[FreshnessResult]) -> QueryContext:
    """
    Assemble a QueryContext from the user question and freshness-checked chunks.

    Args:
        question:          The original user query string.
        freshness_results: Output of freshness.check_freshness().

    Returns:
        A fully populated QueryContext.
    """
    context_chunks: List[ContextChunk] = []
    stale_requests: List[MCPRefreshRequest] = []
    seen_page_ids: set = set()
    citations: List[Citation] = []

    for result in freshness_results:
        chunk = result.chunk
        citation = Citation(
            source=chunk.source,
            page_id=chunk.page_id,
            title=chunk.title,
            url=chunk.url,
        )

        context_chunks.append(ContextChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=chunk.score,
            is_fresh=result.is_fresh,
            age_hours=result.age_hours,
            citation=citation,
        ))

        # Deduplicate citations by page_id
        if chunk.page_id not in seen_page_ids:
            seen_page_ids.add(chunk.page_id)
            citations.append(citation)

        if result.mcp_refresh_request is not None:
            stale_requests.append(result.mcp_refresh_request)

    has_stale = len(stale_requests) > 0

    logger.info(
        "Context built — chunks=%d citations=%d stale=%d",
        len(context_chunks), len(citations), len(stale_requests),
    )

    return QueryContext(
        question=question,
        chunks=context_chunks,
        citations=citations,
        stale_requests=stale_requests,
        total_chunks=len(context_chunks),
        has_stale_chunks=has_stale,
    )
