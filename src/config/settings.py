"""
Central configuration — reads from environment variables via python-dotenv.
All modules import from here; no module reads os.environ directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]          # project root
DATA_DIR = BASE_DIR / "src" / "data"
CHROMA_PATH = BASE_DIR / os.getenv("CHROMA_PATH", "src/data/chroma_db")

# ── Embedding ──────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM: int = 384

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

# ── Vector Store ───────────────────────────────────────────────────────────
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "atlassian_kb")

# ── Retrieval ──────────────────────────────────────────────────────────────
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))
RAG_CANDIDATE_POOL: int = int(os.getenv("RAG_CANDIDATE_POOL", "20"))  # candidates before reranking
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))  # lower — reranker filters quality
FRESHNESS_TTL_HOURS: int = int(os.getenv("RAG_FRESHNESS_TTL_HOURS", "168"))  # 7 days — realistic for KB content

# ── Reranker ───────────────────────────────────────────────────────────────
RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_TOP_K: int = int(os.getenv("RERANKER_TOP_K", "5"))
RERANKER_ENABLED: bool = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
# Minimum cross-encoder logit to include a chunk in final results.
# -1.0 = no filtering (accept all top-K). Raise to e.g. 0.0 to drop weak matches.
RERANKER_SCORE_THRESHOLD: float = float(os.getenv("RERANKER_SCORE_THRESHOLD", "-1.0"))

# ── Groq LLM ───────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TEMPERATURE: float = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
GROQ_MAX_TOKENS: int = int(os.getenv("GROQ_MAX_TOKENS", "1024"))

# ── Atlassian / MCP ────────────────────────────────────────────────────────
ATLASSIAN_URL: str = os.getenv("ATLASSIAN_URL", "")
ATLASSIAN_USERNAME: str = os.getenv("ATLASSIAN_USERNAME", "")
ATLASSIAN_API_TOKEN: str = os.getenv("ATLASSIAN_API_TOKEN", "")

# ── Logging ────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
AUDIT_LOG_PATH: Path = BASE_DIR / os.getenv("AUDIT_LOG_PATH", "src/data/audit.jsonl")
