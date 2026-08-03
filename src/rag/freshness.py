"""
Freshness Validator — checks chunk age against a configurable TTL.

For each RetrievedChunk:
  - Parse the ISO-8601 timestamp stored in metadata
  - Compare age against FRESHNESS_TTL_HOURS
  - Mark as fresh or stale

Stale chunks carry an MCPRefreshRequest — a typed placeholder that the
MCP client (src/mcp/client.py) will consume when it is implemented.
The query pipeline passes stale chunks through unchanged; the MCP layer
is responsible for deciding whether to refresh them.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List

from src.config.settings import FRESHNESS_TTL_HOURS
from src.rag.retriever import RetrievedChunk
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MCPRefreshRequest:
    """
    Placeholder for a live MCP fetch request.
    Populated for every stale chunk so the MCP client knows exactly
    what to re-fetch when it is wired in.
    """
    source: str       # "confluence" | "jira"
    page_id: str
    title: str
    url: str


@dataclass
class FreshnessResult:
    """Freshness verdict for a single chunk."""
    chunk: RetrievedChunk
    is_fresh: bool
    age_hours: float                          # -1.0 if timestamp could not be parsed
    mcp_refresh_request: MCPRefreshRequest | None  # set only when is_fresh=False


def check_freshness(
    chunks: List[RetrievedChunk],
    ttl_hours: int = FRESHNESS_TTL_HOURS,
) -> List[FreshnessResult]:
    """
    Validate freshness for every chunk in the list.

    Args:
        chunks:    Retrieved chunks from the retriever.
        ttl_hours: Maximum acceptable age in hours (default from settings).

    Returns:
        List of FreshnessResult in the same order as the input chunks.
    """
    now = datetime.now(tz=timezone.utc)
    results: List[FreshnessResult] = []

    for chunk in chunks:
        age_hours, is_fresh = _evaluate(chunk.timestamp, now, ttl_hours)

        mcp_request = None
        if not is_fresh:
            mcp_request = MCPRefreshRequest(
                source=chunk.source,
                page_id=chunk.page_id,
                title=chunk.title,
                url=chunk.url,
            )
            logger.info(
                "Stale chunk detected — id=%s age=%.1fh ttl=%dh source=%s page_id=%s",
                chunk.chunk_id, age_hours, ttl_hours, chunk.source, chunk.page_id,
            )

        results.append(FreshnessResult(
            chunk=chunk,
            is_fresh=is_fresh,
            age_hours=age_hours,
            mcp_refresh_request=mcp_request,
        ))

    fresh_count = sum(1 for r in results if r.is_fresh)
    stale_count = len(results) - fresh_count
    logger.info(
        "Freshness check complete — fresh=%d stale=%d ttl=%dh",
        fresh_count, stale_count, ttl_hours,
    )
    return results


def _evaluate(timestamp: str, now: datetime, ttl_hours: int) -> tuple[float, bool]:
    """
    Parse timestamp and return (age_hours, is_fresh).
    Returns (-1.0, True) if the timestamp is missing or unparseable
    so that a bad timestamp never incorrectly marks a chunk as stale.
    """
    if not timestamp:
        logger.warning("Chunk has no timestamp — treating as fresh")
        return -1.0, True

    try:
        # Handle both offset-aware ("Z" suffix) and naive ISO strings
        ts = timestamp.replace("Z", "+00:00")
        chunk_time = datetime.fromisoformat(ts)

        # Make naive datetimes UTC-aware for safe comparison
        if chunk_time.tzinfo is None:
            chunk_time = chunk_time.replace(tzinfo=timezone.utc)

        age_hours = (now - chunk_time).total_seconds() / 3600.0
        return round(age_hours, 2), age_hours <= ttl_hours

    except ValueError:
        logger.warning("Unparseable timestamp '%s' — treating as fresh", timestamp)
        return -1.0, True
