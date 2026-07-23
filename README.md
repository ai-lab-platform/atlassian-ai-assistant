# ai-conf-jira-assistant

> AI Confluence & Jira Knowledge Assistant powered by Atlassian MCP Server, Groq LLM, and a RAG pipeline with vector search.

---

## Table of Contents

- [Overview](#overview)
- [Business Context](#business-context)
- [Architecture](#architecture)
- [RAG Pipeline Architecture](#rag-pipeline-architecture)
- [Tech Stack](#tech-stack)
- [MCP Server Setup](#mcp-server-setup)
- [Vector DB & RAG Pipeline](#vector-db--rag-pipeline)
- [Groq API Setup](#groq-api-setup)
- [Test Data (Jira & Confluence)](#test-data-jira--confluence)
- [Repo Structure](#repo-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running Tests](#running-tests)
- [Acceptance Criteria](#acceptance-criteria)
- [Contributing](#contributing)

---

## Overview

This assistant lets BAs, POs, developers, and scrum masters ask natural-language questions across Confluence and Jira — getting accurate, cited answers in real time. It uses the **Atlassian MCP Server** as the secure retrieval layer, **Groq** as the free LLM backend, and a **RAG pipeline with a vector store** for frequently accessed artifacts.

**Key capabilities:**
- Natural-language Q&A over Confluence pages and Jira issues
- Source citations on every response (Confluence page URL / Jira issue link)
- RBAC-aware retrieval — respects the user's Atlassian permissions
- Draft Jira/Confluence updates for human review (no auto-publish)
- Full audit log: user ID, timestamp, sources used, action outcome
- Sprint/epic/incident summarization

---

## Business Context

| Field | Details |
|---|---|
| Business Function | IT – Software Engineering / Product Delivery |
| Business Problem | Teams lose time searching across Confluence/Jira; context is fragmented; duplicate questions are common; decisions are hard to trace |
| Target Users | Business Analysts, Product Owners, Scrum Masters, Developers, QA Engineers, Support Leads |
| Business Benefits | 25–40% reduction in knowledge discovery time; faster backlog grooming; fewer duplicate tickets; improved onboarding |
| Expected ROI | 20–35% productivity gain for BA/DA/PO/engineering coordination; reduced meeting overhead; faster delivery decisions |
| Implementation Complexity | Low-Medium (2/5) — time to first value: 4–10 weeks for pilot |
| KPIs | Avg time-to-answer; % reduction in duplicate Jira tickets; backlog refinement cycle time; weekly active users; CSAT |

---

## Architecture

<img src="architecture.drawio.svg" alt="Architecture Diagram" width="100%" />

> To edit the diagram, open [`docs/diagrams/architecture.drawio`](docs/diagrams/architecture.drawio) at [app.diagrams.net](https://app.diagrams.net). The SVG export is at [`architecture.drawio.svg`](architecture.drawio.svg).

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER LAYER                                  │
│   BA / PO / Dev / QA  →  Chat UI / Slack / IDE Plugin               │
└────────────────────────────┬────────────────────────────────────────┘
                             │ Natural Language Query
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     ORCHESTRATION LAYER                              │
│                                                                      │
│   ┌──────────────┐    ┌──────────────┐    ┌─────────────────────┐  │
│   │  FastAPI     │    │  Prompt      │    │  Auth / RBAC        │  │
│   │  Gateway     │───▶│  Orchestrator│───▶│  (Atlassian OAuth)  │  │
│   └──────────────┘    └──────┬───────┘    └─────────────────────┘  │
└──────────────────────────────┼──────────────────────────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
┌─────────────────┐  ┌─────────────────┐  ┌──────────────────────┐
│  GROQ LLM API   │  │  ATLASSIAN MCP  │  │  VECTOR STORE (RAG)  │
│  (llama-3.3-70b)│  │  SERVER         │  │  ChromaDB / Qdrant   │
│                 │  │                 │  │                      │
│  - Chat         │  │  - Confluence   │  │  - Embedded chunks   │
│  - Summarize    │  │    Search       │  │  - Semantic search   │
│  - Draft        │  │  - Jira Search  │  │  - Frequent artifact │
└─────────────────┘  │  - Page Read    │  │    cache             │
                     │  - Issue CRUD   │  └──────────────────────┘
                     └─────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
┌─────────────────┐  ┌─────────────────┐  ┌──────────────────────┐
│  CONFLUENCE     │  │  JIRA           │  │  AUDIT LOG           │
│  Cloud/DC       │  │  Cloud/DC       │  │  (user, ts, sources, │
│                 │  │                 │  │   action outcome)    │
└─────────────────┘  └─────────────────┘  └──────────────────────┘
```

### Component Responsibilities

| Component | Role |
|---|---|
| FastAPI Gateway | REST/WebSocket entry point; handles auth tokens |
| Prompt Orchestrator | Builds context-aware prompts; routes to MCP or vector store |
| Atlassian MCP Server | Secure, permission-aware bridge to Confluence & Jira APIs |
| Groq LLM | Free-tier LLM inference (llama-3.3-70b-versatile) |
| Vector Store | ChromaDB (local dev) / Qdrant (prod); stores embedded Confluence/Jira chunks |
| RBAC Layer | Validates Atlassian OAuth token before every retrieval call |
| Audit Logger | Appends every interaction to structured log (JSONL) |

---

## RAG Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                            │
│                                                                      │
│  Confluence Pages ──┐                                                │
│  Jira Issues ───────┼──▶ Chunker ──▶ Embedder ──▶ Vector Store     │
│  Comments/Runbooks ─┘    (512 tok)   (all-MiniLM  (ChromaDB/Qdrant) │
│                                       -L6-v2)                        │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                               │
│                                                                      │
│  User Query                                                          │
│      │                                                               │
│      ▼                                                               │
│  Query Embedder ──▶ Vector Store ──▶ Top-K Chunks (k=5)            │
│                          │                                           │
│                          ▼                                           │
│                   MCP Live Fetch (if chunk age > threshold)          │
│                          │                                           │
│                          ▼                                           │
│                   Context Assembly                                   │
│                   [chunks + live data + user query]                  │
│                          │                                           │
│                          ▼                                           │
│                   Groq LLM (llama-3.3-70b)                          │
│                          │                                           │
│                          ▼                                           │
│                   Response + Citations + Confidence Score            │
│                          │                                           │
│                          ▼                                           │
│                   Audit Logger ──▶ JSONL log file                   │
└─────────────────────────────────────────────────────────────────────┘
```

### RAG Pipeline Details

| Stage | Tool/Model | Config |
|---|---|---|
| Chunking | LangChain RecursiveCharacterTextSplitter | chunk_size=512, overlap=64 |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | dim=384, free/local |
| Vector Store (dev) | ChromaDB (local persistent) | `./data/chroma_db` |
| Vector Store (prod) | Qdrant | Docker or Qdrant Cloud free tier |
| Retrieval | Cosine similarity, top-k=5 | Configurable via `config/rag.yaml` |
| LLM | Groq `llama-3.3-70b-versatile` | temp=0.1, max_tokens=1024 |
| Re-ranking | Cross-encoder (optional) | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Freshness check | MCP live fetch if chunk > 24h old | Configurable TTL |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | [Groq](https://console.groq.com) — `llama-3.3-70b-versatile` (free tier) |
| MCP Server | [Atlassian MCP Server](https://github.com/sooperset/mcp-atlassian) |
| Orchestration | LangChain + custom prompt templates |
| API | FastAPI |
| Vector DB (dev) | ChromaDB |
| Vector DB (prod) | Qdrant |
| Embeddings | sentence-transformers (local, free) |
| Auth | Atlassian OAuth 2.0 / API token |
| Audit | JSONL file / optional PostgreSQL |
| Testing | pytest |
| Containerization | Docker + docker-compose |

---

## MCP Server Setup

The [Atlassian MCP Server](https://github.com/sooperset/mcp-atlassian) provides a standardized Model Context Protocol interface to Confluence and Jira.

### 1. Install the MCP Server

```bash
# Using uvx (recommended)
uvx mcp-atlassian

# Or install via pip
pip install mcp-atlassian
```

### 2. Configure MCP Server

Create `config/mcp_config.json`:

```json
{
  "mcpServers": {
    "atlassian": {
      "command": "uvx",
      "args": ["mcp-atlassian"],
      "env": {
        "CONFLUENCE_URL": "https://<your-domain>.atlassian.net/wiki",
        "CONFLUENCE_USERNAME": "<your-email>",
        "CONFLUENCE_API_TOKEN": "<your-atlassian-api-token>",
        "JIRA_URL": "https://<your-domain>.atlassian.net",
        "JIRA_USERNAME": "<your-email>",
        "JIRA_API_TOKEN": "<your-atlassian-api-token>"
      }
    }
  }
}
```

### 3. Available MCP Tools (used by this assistant)

| MCP Tool | Description |
|---|---|
| `confluence_search` | Full-text search across Confluence spaces |
| `confluence_get_page` | Fetch a specific page by ID or title |
| `confluence_get_page_children` | Get child pages of a parent |
| `jira_search` | JQL-based Jira issue search |
| `jira_get_issue` | Fetch a specific Jira issue |
| `jira_get_project_issues` | Get all issues in a project |
| `jira_create_issue` | Create a Jira issue (draft mode — human approval required) |
| `jira_update_issue` | Update a Jira issue (draft mode — human approval required) |

### 4. Integrate MCP in the Application

The MCP client is initialized in `src/mcp/client.py`. The orchestrator calls MCP tools via the `MCPClient` wrapper which:
- Injects the user's Atlassian OAuth token per request (RBAC enforcement)
- Returns structured results with source URLs for citation
- Raises `PermissionError` if the user lacks access to the requested space/project

```python
# Example usage in orchestrator
from src.mcp.client import MCPClient

mcp = MCPClient(user_token=request.atlassian_token)
results = await mcp.call("confluence_search", query="sprint 42 retrospective")
```

### 5. Atlassian API Token

1. Go to [https://id.atlassian.com/manage-profile/security/api-tokens](https://id.atlassian.com/manage-profile/security/api-tokens)
2. Click **Create API token**
3. Copy the token and add it to your `.env` file as `ATLASSIAN_API_TOKEN`

---

## Vector DB & RAG Pipeline

### ChromaDB (Local Dev)

```bash
pip install chromadb
# No server needed — persistent local storage at ./data/chroma_db
```

### Qdrant (Production)

```bash
# Run Qdrant locally via Docker
docker run -p 6333:6333 -v $(pwd)/data/qdrant_storage:/qdrant/storage qdrant/qdrant

# Or use Qdrant Cloud free tier: https://cloud.qdrant.io
```

### Ingestion

Run the ingestion script to pull Confluence/Jira data and populate the vector store:

```bash
# Ingest Confluence spaces
python scripts/ingest.py --source confluence --space "PROJ,ENG,OPS"

# Ingest Jira projects
python scripts/ingest.py --source jira --project "PROJ,PLATFORM"

# Full ingest
python scripts/ingest.py --source all
```

### RAG Config

Edit `config/rag.yaml` to tune the pipeline:

```yaml
chunking:
  chunk_size: 512
  chunk_overlap: 64

retrieval:
  top_k: 5
  similarity_threshold: 0.7
  freshness_ttl_hours: 24

embedding:
  model: "sentence-transformers/all-MiniLM-L6-v2"

vector_store:
  provider: "chromadb"          # chromadb | qdrant
  chroma_path: "./data/chroma_db"
  qdrant_url: "http://localhost:6333"
  collection_name: "atlassian_kb"
```

---

## Groq API Setup

All team members need a free Groq API key to run and test the assistant.

### Steps

1. Go to [https://console.groq.com](https://console.groq.com)
2. Sign up with your email (free — no credit card required)
3. Navigate to **API Keys** → **Create API Key**
4. Copy the key and add it to your local `.env` file:

```env
GROQ_API_KEY=gsk_<your_key_here>
```

### Model Used

```
llama-3.3-70b-versatile
```

Free tier limits (as of 2025): 14,400 requests/day, 500,000 tokens/minute — sufficient for development and pilot testing.

### Test Your Key

```bash
python scripts/test_groq.py
```

---

## Test Data (Jira & Confluence)

Seed scripts are in `data/test_data/`. They create realistic Confluence pages and Jira issues for local testing without needing a live Atlassian instance.

### Confluence Test Pages

| Space | Page Title | Purpose |
|---|---|---|
| PROJ | Sprint 42 Planning | Sprint planning notes with goals and capacity |
| PROJ | Sprint 42 Retrospective | Retro action items and team feedback |
| ENG | API Gateway Architecture | Architecture decision record |
| ENG | Incident Runbook - P1 | On-call runbook for P1 incidents |
| OPS | Release Notes v2.4.0 | Release notes with feature list and known issues |
| OPS | Onboarding Guide - New Engineers | Step-by-step onboarding checklist |

### Jira Test Issues

| Project | Issue Key | Type | Summary |
|---|---|---|---|
| PROJ | PROJ-101 | Epic | User Authentication Revamp |
| PROJ | PROJ-102 | Story | Implement OAuth 2.0 login flow |
| PROJ | PROJ-103 | Bug | Login redirect fails on Safari |
| PROJ | PROJ-104 | Task | Update API docs for auth endpoints |
| PROJ | PROJ-105 | Story | Add MFA support |
| PLATFORM | PLAT-201 | Epic | Platform Observability |
| PLATFORM | PLAT-202 | Story | Integrate Datadog APM |
| PLATFORM | PLAT-203 | Bug | Memory leak in event processor |

### Load Test Data

```bash
# Load mock data into local vector store (no Atlassian account needed)
python data/test_data/seed_vector_store.py

# Load into a real Atlassian sandbox (requires credentials)
python data/test_data/seed_atlassian.py
```

---

## Repo Structure

```
ai-conf-jira-assistant/
├── README.md
├── .env.example                    # Environment variable template
├── .gitignore
├── docker-compose.yml              # Qdrant + app services
├── requirements.txt
│
├── config/
│   ├── mcp_config.json             # MCP server configuration
│   └── rag.yaml                    # RAG pipeline tuning
│
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── orchestrator.py         # Main prompt orchestration logic
│   │   └── prompts.py              # Prompt templates
│   ├── mcp/
│   │   ├── __init__.py
│   │   └── client.py               # MCP client wrapper (RBAC-aware)
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingestion.py            # Chunking + embedding + upsert
│   │   ├── retriever.py            # Vector search + freshness check
│   │   └── embedder.py             # Embedding model wrapper
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI app entry point
│   │   └── routes.py               # /query, /draft, /ingest endpoints
│   └── auth/
│       ├── __init__.py
│       └── rbac.py                 # Atlassian token validation
│
├── tests/
│   ├── unit/
│   │   ├── test_orchestrator.py
│   │   ├── test_retriever.py
│   │   └── test_rbac.py
│   └── integration/
│       ├── test_mcp_client.py
│       └── test_rag_pipeline.py
│
├── scripts/
│   ├── ingest.py                   # CLI ingestion runner
│   └── test_groq.py                # Groq API key smoke test
│
├── data/
│   └── test_data/
│       ├── confluence_pages.json   # Mock Confluence pages
│       ├── jira_issues.json        # Mock Jira issues
│       ├── seed_vector_store.py    # Load mock data → vector store
│       └── seed_atlassian.py       # Load mock data → real Atlassian
│
└── docs/
    └── diagrams/
        └── architecture.drawio     # draw.io architecture diagram
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker (for Qdrant in prod mode)
- Groq API key (free — see [Groq API Setup](#groq-api-setup))
- Atlassian API token (see [MCP Server Setup](#mcp-server-setup))

### Install

```bash
git clone https://github.com/<your-org>/ai-conf-jira-assistant.git
cd ai-conf-jira-assistant

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env with your Groq API key and Atlassian credentials
```

### Run (Dev Mode)

```bash
# Start the API server
uvicorn src.api.main:app --reload --port 8000

# In another terminal, ingest test data
python data/test_data/seed_vector_store.py

# Test a query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the action items from Sprint 42 retro?"}'
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your values.

```env
# Groq
GROQ_API_KEY=gsk_<your_groq_api_key>
GROQ_MODEL=llama-3.3-70b-versatile

# Atlassian
ATLASSIAN_URL=https://<your-domain>.atlassian.net
ATLASSIAN_USERNAME=<your-email>
ATLASSIAN_API_TOKEN=<your-atlassian-api-token>

# Vector Store
VECTOR_STORE_PROVIDER=chromadb
CHROMA_PATH=./data/chroma_db
QDRANT_URL=http://localhost:6333

# RAG
RAG_TOP_K=5
RAG_FRESHNESS_TTL_HOURS=24

# App
LOG_LEVEL=INFO
AUDIT_LOG_PATH=./data/audit.jsonl
```

---

## Running Tests

```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/

# Integration tests (requires .env configured)
pytest tests/integration/

# With coverage
pytest --cov=src --cov-report=term-missing
```

---

## Acceptance Criteria

| # | Criteria | Status |
|---|---|---|
| AC1 | Responses include source citations (Confluence page URL / Jira issue link) | 🔲 |
| AC2 | Access control follows user's Atlassian permissions (no data leakage) | 🔲 |
| AC3 | Latest-status queries return concise summary of artifacts updated in configurable period | 🔲 |
| AC4 | Assistant drafts (does not auto-publish) Jira/Confluence updates for human review | 🔲 |
| AC5 | All interactions logged with user ID, timestamp, sources used, action outcome | 🔲 |
| AC6 | Pilot: ≥25% reduction in knowledge discovery time + positive CSAT trend | 🔲 |

---

## Contributing

1. Branch from `main` using `feature/<ticket-id>-short-description`
2. Run `pytest` before raising a PR
3. All PRs require at least one reviewer approval
4. Do not commit `.env` — use `.env.example` for new variables
