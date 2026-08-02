"""
FastAPI application entry point.

Existing systems (Auth, RBAC, Audit Logger, MCP) are assumed to be integrated
externally. Stubs mark the integration points.

Run:
    uvicorn src.api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from src.rag.ingestion import run_ingestion, IngestionResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Atlassian AI Assistant — RAG Pipeline",
    description="Ingestion and query pipeline for Confluence & Jira knowledge base.",
    version="1.0.0",
)


# ── Request / Response schemas ─────────────────────────────────────────────

class IngestionResponse(BaseModel):
    success: bool
    documents_loaded: int
    chunks_created: int
    chunks_upserted: int
    errors: list[str]


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
def health_check() -> dict:
    return {"status": "ok"}


@app.post(
    "/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ingestion"],
    summary="Trigger full ingestion pipeline (Confluence + Jira → ChromaDB)",
)
def trigger_ingestion() -> IngestionResponse:
    """
    Loads all Confluence and Jira documents, chunks them, generates embeddings,
    and upserts into ChromaDB.

    Integration points (handled by existing systems):
      - Auth middleware validates Bearer token before this handler runs
      - RBAC layer checks the caller has 'ingest' permission
      - Audit logger records this action after response is returned
    """
    logger.info("POST /ingest — starting ingestion pipeline")

    result: IngestionResult = run_ingestion()

    if not result.success:
        logger.error("Ingestion completed with errors: %s", result.errors)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"errors": result.errors},
        )

    return IngestionResponse(
        success=result.success,
        documents_loaded=result.documents_loaded,
        chunks_created=result.chunks_created,
        chunks_upserted=result.chunks_upserted,
        errors=result.errors,
    )
