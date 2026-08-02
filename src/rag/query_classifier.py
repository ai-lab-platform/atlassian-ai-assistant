"""
Query Classifier — determines the intent of a user query and extracts
raw filter fields before any entity resolution occurs.

Four intent types:

  ID_QUERY
    Query contains one or more Jira/Confluence IDs (PROJ-101, CONF-003).
    Exact page_id lookup is used — no embedding, no metadata filter.

  METADATA_QUERY
    Query expresses a structured filter: assignee, author, status,
    priority, issue_type, or project.
    Raw extracted values are returned (e.g. {"assignee": "praba"}).
    The entity resolver converts these to ChromaDB-queryable values.

  SEMANTIC_QUERY
    Open-ended natural language question with no structured signals.
    Embedding + reranker pipeline is used.

  UNKNOWN_QUERY
    Too short, gibberish, or no meaningful tokens.
    Returns empty result without hitting any retrieval backend.

Responsibilities:
  - Classify intent from query text alone.
  - Extract raw field values (names, keywords) without resolving them.
  - No ChromaDB access, no embedding, no external calls.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Matches Jira/Confluence IDs: PROJ-101, CONF-003, PLAT-203
_ID_PATTERN = re.compile(r"\b([A-Z][A-Z0-9]+-\d+)\b")

# Minimum meaningful token length for SEMANTIC vs UNKNOWN classification
_MIN_QUERY_TOKENS = 2
_MIN_TOKEN_LENGTH = 2


class IntentType(str, Enum):
    ID_QUERY       = "ID_QUERY"
    METADATA_QUERY = "METADATA_QUERY"
    SEMANTIC_QUERY = "SEMANTIC_QUERY"
    UNKNOWN_QUERY  = "UNKNOWN_QUERY"


@dataclass
class QueryIntent:
    """
    Structured result of query classification.

    Fields:
        intent   : classified intent type
        ids      : list of extracted IDs (ID_QUERY only)
        filters  : raw extracted filter values (METADATA_QUERY only)
                   keys are metadata field names, values are raw strings
                   e.g. {"assignee": "praba", "issue_type": "bug"}
    """
    intent:  IntentType
    ids:     List[str]            = field(default_factory=list)
    filters: Dict[str, str]       = field(default_factory=dict)


# ── Metadata signal patterns ───────────────────────────────────────────────
# Each tuple: (field_name, compiled_pattern, group_index_for_value)
# Patterns are ordered most-specific → least-specific within each field.

_ASSIGNEE_PATTERNS: List[re.Pattern] = [
    re.compile(r"(?:assigned to|assignee|owned by|owner)\s+([a-z0-9._-]+)"),
    re.compile(r"([a-z0-9._-]+)'?s\s+(?:jiras?|tickets?|issues?|tasks?|stories?|bugs?)"),
    re.compile(r"(?:jiras?|tickets?|issues?|tasks?|stories?|bugs?)\s+(?:for|of|by)\s+([a-z0-9._-]+)"),
    re.compile(r"\bfor\s+([a-z0-9._-]+)\s*[?.]?\s*$"),
    re.compile(r"what\s+(?:is|does|are|has)\s+([a-z0-9._-]+)\s+(?:working on|assigned|owns?|done|created|reported)"),
]

_REPORTER_PATTERNS: List[re.Pattern] = [
    re.compile(r"(?:reported by|raised by|submitted by|filed by)\s+([a-z0-9._-]+)"),
    re.compile(r"(?:tickets?|issues?|jiras?|bugs?)\s+(?:reported|raised|submitted|filed|created)\s+by\s+([a-z0-9._-]+)"),
    re.compile(r"reported\s+to\s+([a-z0-9._-]+)"),
    re.compile(r"issues\s+created\s+by\s+([a-z0-9._-]+)"),
]

_AUTHOR_PATTERNS: List[re.Pattern] = [
    re.compile(r"(?:created by|author|written by|pages by|docs by)\s+([a-z0-9._-]+)"),
    re.compile(r"what\s+has\s+([a-z0-9._-]+)\s+(?:created|written|authored|reported)"),
]

_STATUS_PATTERN = re.compile(
    r"\b(in progress|to do|done|closed|open|todo|resolved|completed)\b"
)

_PRIORITY_PATTERN = re.compile(
    r"\b(critical|high|medium|low)\s+(?:priority\s+)?(?:jiras?|tickets?|issues?|bugs?|stories?|tasks?)"
    r"|(?:priority\s+is\s+)(critical|high|medium|low)"
    r"|\b(critical|high|medium|low)\s+bugs?\b"
)

_ISSUE_TYPE_PATTERN = re.compile(
    r"\b(bugs?|stories?|epics?|tasks?|subtasks?)\b"
    r"(?:\s+(?:assigned|for|in|by|from|about))?"
)

_PROJECT_PATTERN = re.compile(
    r"(?:project|in project|under project|from project)\s+([a-z0-9_-]+)"
)

# Words that indicate a metadata query even without a specific field value
_METADATA_SIGNAL_WORDS = frozenset({
    "assigned", "assignee", "reporter", "author", "created by",
    "tickets", "issues", "jiras", "bugs", "stories", "tasks",
    "status", "priority", "project", "in progress", "done", "closed",
})

# Stop words — tokens that are too generic to indicate semantic intent
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "have", "has", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in",
    "on", "at", "by", "for", "with", "about", "from", "into",
    "what", "who", "where", "when", "why", "how", "which",
    "show", "get", "find", "list", "tell", "give", "me",
})


# Words that must never be captured as a person name in assignee patterns.
# Includes truncated forms that arise when the possessive pattern strips a
# trailing 's' (e.g. "progress jiras" -> "progres" via the possessive match).
_PERSON_EXCLUSIONS = frozenset({
    "progress", "progres", "done", "closed", "open", "todo", "resolved",
    "completed", "active", "high", "medium", "low", "critical",
    "bug", "story", "epic", "task", "subtask", "jira", "ticket",
    "issue", "project", "all", "any", "new", "old", "my", "our",
})


def classify(query: str) -> QueryIntent:
    """
    Classify the intent of a user query and extract raw filter fields.

    Args:
        query: Raw user query string.

    Returns:
        QueryIntent with intent type and any extracted ids/filters.
    """
    query = query.strip()
    q_lower = query.lower()

    # ── 1. ID query ────────────────────────────────────────────────────────
    ids = list(dict.fromkeys(_ID_PATTERN.findall(query.upper())))
    if ids:
        logger.info("Classified as ID_QUERY: %s", ids)
        return QueryIntent(intent=IntentType.ID_QUERY, ids=ids)

    # ── 2. Metadata query ──────────────────────────────────────────────────
    filters: Dict[str, str] = {}

    # Assignee
    for pattern in _ASSIGNEE_PATTERNS:
        m = pattern.search(q_lower)
        if m:
            name = m.group(1).strip()
            if name and name not in _STOP_WORDS and name not in _PERSON_EXCLUSIONS:
                filters["assignee"] = name
                break

    # Reporter (only if assignee not already found)
    if "assignee" not in filters:
        for pattern in _REPORTER_PATTERNS:
            m = pattern.search(q_lower)
            if m:
                name = next((g for g in m.groups() if g is not None), "").strip()
                if name and name not in _STOP_WORDS and name not in _PERSON_EXCLUSIONS:
                    filters["reporter"] = name
                    break

    # Author (only if assignee and reporter not already found)
    if "assignee" not in filters and "reporter" not in filters:
        for pattern in _AUTHOR_PATTERNS:
            m = pattern.search(q_lower)
            if m:
                # group count varies by pattern — find first non-None group
                name = next((g for g in m.groups() if g is not None), "").strip()
                if name and name not in _STOP_WORDS and name not in _PERSON_EXCLUSIONS:
                    filters["author"] = name
                    break

    # Status
    m = _STATUS_PATTERN.search(q_lower)
    if m:
        filters["status"] = m.group(1).strip()

    # Priority
    m = _PRIORITY_PATTERN.search(q_lower)
    if m:
        value = next(g for g in m.groups() if g is not None)
        filters["priority"] = value.strip()

    # Issue type — only when combined with other metadata signals,
    # and only for known valid type keywords to avoid false positives
    _VALID_ISSUE_TYPES = {"bug", "story", "epic", "task", "subtask"}
    if filters:
        m = _ISSUE_TYPE_PATTERN.search(q_lower)
        if m:
            raw = m.group(1).rstrip("s")  # normalise plural: "bugs" -> "bug"
            raw = raw.strip()
            if raw in _VALID_ISSUE_TYPES:
                filters["issue_type"] = raw

    # Project
    m = _PROJECT_PATTERN.search(q_lower)
    if m:
        filters["project"] = m.group(1).strip().upper()

    if filters:
        logger.info("Classified as METADATA_QUERY: filters=%s", filters)
        return QueryIntent(intent=IntentType.METADATA_QUERY, filters=filters)

    # ── 3. Unknown query ───────────────────────────────────────────────────
    meaningful_tokens = [
        t for t in re.split(r"\W+", q_lower)
        if len(t) >= _MIN_TOKEN_LENGTH and t not in _STOP_WORDS
    ]
    if len(meaningful_tokens) < _MIN_QUERY_TOKENS:
        logger.info("Classified as UNKNOWN_QUERY: too few meaningful tokens")
        return QueryIntent(intent=IntentType.UNKNOWN_QUERY)

    # ── 4. Semantic query ──────────────────────────────────────────────────
    logger.info("Classified as SEMANTIC_QUERY")
    return QueryIntent(intent=IntentType.SEMANTIC_QUERY)
