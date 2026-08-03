"""
Query Pipeline Orchestrator.

Single public entry point for the query side of the RAG pipeline.

Flow:
    query string
        |
        v
    retriever.retrieve()          — embed query, cosine search, top-K chunks
        |
        v
    freshness.check_freshness()   — TTL validation, MCP refresh requests flagged
        |
        v
    context_builder.build_context() — assemble QueryContext
        |
        v
    QueryContext                  — returned to caller (LLM layer / API)

The LLM call, MCP fetch, and API layer are intentionally outside this module.
"""

from src.config.settings import RAG_TOP_K, FRESHNESS_TTL_HOURS
from src.rag.retriever import retrieve
from src.rag.freshness import check_freshness
from src.rag.context_builder import build_context, QueryContext
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_query(
    question: str,
    top_k: int = RAG_TOP_K,
    ttl_hours: int = FRESHNESS_TTL_HOURS,
) -> QueryContext:
    """
    Execute the full query pipeline for a user question.

    Args:
        question:  The user's natural-language question.
        top_k:     Number of chunks to retrieve (default from settings).
        ttl_hours: Freshness TTL in hours (default from settings).

    Returns:
        QueryContext containing chunks, citations, and stale MCP requests.

    Raises:
        ValueError: If question is empty.
        RuntimeError: If retrieval or context assembly fails.
    """
    question = question.strip()
    if not question:
        raise ValueError("Query question must not be empty.")

    logger.info("Query pipeline started — question: %.100s...", question)

    try:
        # Step 1: Retrieve top-K semantically similar chunks
        chunks = retrieve(question, top_k=top_k)

        if not chunks:
            logger.warning("No chunks retrieved above similarity threshold for query.")
            # Return an empty context rather than raising — caller decides how to handle
            return QueryContext(
                question=question,
                chunks=[],
                citations=[],
                stale_requests=[],
                total_chunks=0,
                has_stale_chunks=False,
            )

        # Step 2: Validate freshness of each chunk
        freshness_results = check_freshness(chunks, ttl_hours=ttl_hours)

        # Step 3: Assemble the final context object
        context = build_context(question, freshness_results)

        logger.info(
            "Query pipeline complete — chunks=%d citations=%d stale=%d",
            context.total_chunks,
            len(context.citations),
            len(context.stale_requests),
        )
        return context

    except Exception as exc:
        logger.error("Query pipeline failed: %s", exc, exc_info=True)
        raise RuntimeError(f"Query pipeline failed: {exc}") from exc


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.rag.query_pipeline \"your question here\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    print(f"\nQuestion: {question}\n")
    ctx = run_query(question)

    print(f"Chunks retrieved : {ctx.total_chunks}")
    print(f"Has stale chunks : {ctx.has_stale_chunks}")
    print(f"\nCitations:")
    for c in ctx.citations:
        print(f"  [{c.source.upper()}] {c.title}")
        print(f"           {c.url}")
    print(f"\nContext:\n{ctx.context_text()}")
