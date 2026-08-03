"""
Document Loader — reads Confluence and Jira JSON files and normalises them
into a uniform Document schema consumed by the chunker.

Metadata design principles:
  - Every field that could be used for filtering is captured explicitly
  - Field names are consistent across sources where possible
  - No data is lost — raw fields are preserved in metadata
  - ChromaDB-safe types only (str, int, float, bool)
"""

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

from src.config.settings import DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """Normalised document shared across the entire pipeline."""
    page_content: str
    metadata: dict = field(default_factory=dict)


def _load_json(path: Path) -> list:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_confluence_documents(path: Path | None = None) -> List[Document]:
    """
    Load Confluence pages from JSON and return normalised Documents.

    Metadata captured per document:
      source, page_id, title, space, parent_page,
      author, created_date, updated_date, url
    """
    file_path = path or DATA_DIR / "confluence.json"
    raw = _load_json(file_path)
    docs: List[Document] = []

    for page in raw:
        docs.append(Document(
            page_content=f"{page['title']}\n\n{page['body']}",
            metadata={
                "source":       "confluence",
                "page_id":      page["page_id"],
                "title":        page["title"],
                "space":        page.get("space", ""),
                "parent_page":  page.get("parent_page", ""),
                "author":       page.get("author", ""),
                "created_date": page.get("created", ""),
                "updated_date": page.get("last_modified", ""),
                # Keep timestamp as alias for freshness checker compatibility
                "timestamp":    page.get("last_modified", ""),
                "url":          page.get("url", ""),
            },
        ))

    logger.info("Loaded %d Confluence documents from %s", len(docs), file_path)
    return docs


def load_jira_documents(path: Path | None = None) -> List[Document]:
    """
    Load Jira issues from JSON and return normalised Documents.

    Metadata captured per document:
      source, page_id (=issue_key), issue_key, project,
      issue_type, priority, status, assignee, reporter,
      created_date, updated_date, title, url
    """
    file_path = path or DATA_DIR / "jira.json"
    raw = _load_json(file_path)
    docs: List[Document] = []

    for issue in raw:
        # Structured page_content — sections are clearly delimited
        # so the source-specific chunker can split on them
        content_parts = [
            issue["summary"],
            "",
            f"Type: {issue.get('type', '')} | "
            f"Status: {issue.get('status', '')} | "
            f"Priority: {issue.get('priority', '')} | "
            f"Project: {issue.get('project', '')}",
            f"Assignee: {issue.get('assignee', '')} | "
            f"Reporter: {issue.get('reporter', '')}",
            "",
            issue.get("description", ""),
        ]
        docs.append(Document(
            page_content="\n".join(content_parts),
            metadata={
                "source":       "jira",
                "page_id":      issue["issue_key"],
                "issue_key":    issue["issue_key"],
                "title":        issue["summary"],
                "project":      issue.get("project", ""),
                "issue_type":   issue.get("type", ""),
                "priority":     issue.get("priority", ""),
                "status":       issue.get("status", ""),
                "assignee":     issue.get("assignee", ""),
                "reporter":     issue.get("reporter", ""),
                "created_date": issue.get("created", ""),
                "updated_date": issue.get("updated", ""),
                # Keep timestamp as alias for freshness checker compatibility
                "timestamp":    issue.get("updated", ""),
                "url":          issue.get("url", ""),
            },
        ))

    logger.info("Loaded %d Jira documents from %s", len(docs), file_path)
    return docs


def load_all_documents() -> List[Document]:
    """Load and merge all Confluence and Jira documents."""
    confluence_docs = load_confluence_documents()
    jira_docs = load_jira_documents()
    all_docs = confluence_docs + jira_docs
    logger.info("Total documents loaded: %d", len(all_docs))
    return all_docs
