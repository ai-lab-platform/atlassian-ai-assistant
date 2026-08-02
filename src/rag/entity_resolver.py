"""
Entity Resolver — resolves raw query values to exact ChromaDB metadata values.

Problem:
  The classifier extracts "praba" from "tickets assigned to praba".
  ChromaDB stores "praba@example.com".
  The resolver bridges this gap without hardcoded name mappings.

Approach:
  1. On first resolution for a given field, fetch all distinct values
     for that field from ChromaDB and cache them in memory.
  2. For person fields (assignee, author, reporter):
     - Extract the local part of each email (before @)
     - Check if the raw query value is a case-insensitive substring
       of the local part, or the local part starts with the raw value
     - Return the full email on match
  3. For enum fields (status, priority, issue_type, project):
     - Case-insensitive exact match against known canonical values
     - Fallback to ChromaDB-stored values if not in canonical map

Resolution returns None when no match is found.
The retriever treats None on a person field as a hard stop —
it does NOT fall back to semantic search.

No external dependencies. No hardcoded name-to-email mappings.
"""

from typing import Dict, List, Optional, Set

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Canonical value maps for enum fields ──────────────────────────────────
# These normalise natural-language variations to the exact values stored
# in ChromaDB metadata.

_STATUS_CANONICAL: Dict[str, str] = {
    "in progress": "In Progress",
    "inprogress":  "In Progress",
    "active":      "In Progress",
    "done":        "Done",
    "closed":      "Done",
    "resolved":    "Done",
    "completed":   "Done",
    "open":        "To Do",
    "todo":        "To Do",
    "to do":       "To Do",
    "backlog":     "To Do",
}

_PRIORITY_CANONICAL: Dict[str, str] = {
    "critical": "Critical",
    "high":     "High",
    "medium":   "Medium",
    "med":      "Medium",
    "low":      "Low",
}

_ISSUE_TYPE_CANONICAL: Dict[str, str] = {
    "bug":     "Bug",
    "story":   "Story",
    "epic":    "Epic",
    "task":    "Task",
    "subtask": "Sub-task",
}

# Person fields — values are emails; resolution uses local-part matching
_PERSON_FIELDS: Set[str] = {"assignee", "author", "reporter"}

# Enum fields — values are normalised via canonical maps above
_ENUM_FIELDS: Dict[str, Dict[str, str]] = {
    "status":     _STATUS_CANONICAL,
    "priority":   _PRIORITY_CANONICAL,
    "issue_type": _ISSUE_TYPE_CANONICAL,
}


class EntityResolver:
    """
    Resolves raw query values to exact ChromaDB metadata values.

    Lazy-loads distinct field values from ChromaDB on first use per field.
    Thread-safe for read-only access after initial population.
    """

    def __init__(self) -> None:
        # Cache: field_name -> list of distinct values stored in ChromaDB
        self._cache: Dict[str, List[str]] = {}

    def resolve(self, field: str, raw_value: str) -> Optional[str]:
        """
        Resolve a raw extracted value to its exact ChromaDB metadata value.

        Args:
            field:     Metadata field name (e.g. "assignee", "status").
            raw_value: Raw string extracted from the query (e.g. "praba", "high").

        Returns:
            Exact metadata value if resolved, None if no match found.
        """
        if not raw_value:
            return None

        raw_lower = raw_value.lower().strip()

        if field in _PERSON_FIELDS:
            return self._resolve_person(field, raw_lower)

        if field in _ENUM_FIELDS:
            return self._resolve_enum(field, raw_lower)

        if field == "project":
            return self._resolve_project(raw_value.upper())

        logger.warning("EntityResolver: unknown field '%s'", field)
        return None

    def _resolve_person(self, field: str, raw_lower: str) -> Optional[str]:
        """
        Resolve a person name to a full email address.

        Matching strategy (in order):
          1. Exact local-part match: "bob" matches "bob@example.com"
          2. Prefix match: "bo" matches "bob@example.com"
          3. Substring match: "rab" matches "praba@example.com"

        Returns the first match found. If multiple emails share the same
        prefix, the shortest local-part wins (most specific match).
        """
        candidates = self._get_field_values(field)
        if not candidates:
            logger.info("EntityResolver: no stored values for field '%s'", field)
            return None

        exact: List[str] = []
        prefix: List[str] = []
        substring: List[str] = []

        for email in candidates:
            if not email or "@" not in email:
                continue
            local = email.split("@")[0].lower()

            if local == raw_lower:
                exact.append(email)
            elif local.startswith(raw_lower):
                prefix.append(email)
            elif raw_lower in local:
                substring.append(email)

        # Return best match in priority order
        for bucket in (exact, prefix, substring):
            if bucket:
                # Among ties, prefer shortest local part (most specific)
                resolved = min(bucket, key=lambda e: len(e.split("@")[0]))
                logger.info(
                    "EntityResolver: '%s' -> '%s' (field=%s)",
                    raw_lower, resolved, field,
                )
                return resolved

        logger.info(
            "EntityResolver: no match for '%s' in field '%s' (candidates: %s)",
            raw_lower, field, candidates,
        )
        return None

    def _resolve_enum(self, field: str, raw_lower: str) -> Optional[str]:
        """
        Resolve a status/priority/issue_type value via canonical map.
        Falls back to case-insensitive match against ChromaDB-stored values.
        """
        canonical_map = _ENUM_FIELDS[field]

        # Direct canonical lookup
        if raw_lower in canonical_map:
            resolved = canonical_map[raw_lower]
            logger.info("EntityResolver: '%s' -> '%s' (field=%s, canonical)", raw_lower, resolved, field)
            return resolved

        # Fallback: case-insensitive match against stored values
        stored = self._get_field_values(field)
        for value in stored:
            if value.lower() == raw_lower:
                logger.info("EntityResolver: '%s' -> '%s' (field=%s, stored)", raw_lower, value, field)
                return value

        logger.info("EntityResolver: no match for '%s' in field '%s'", raw_lower, field)
        return None

    def _resolve_project(self, raw_upper: str) -> Optional[str]:
        """
        Resolve a project name — case-insensitive match against stored values.
        """
        stored = self._get_field_values("project")
        for value in stored:
            if value.upper() == raw_upper:
                logger.info("EntityResolver: project '%s' -> '%s'", raw_upper, value)
                return value

        logger.info("EntityResolver: no match for project '%s'", raw_upper)
        return None

    def _get_field_values(self, field: str) -> List[str]:
        """
        Return all distinct non-empty values for a metadata field from ChromaDB.
        Results are cached after the first fetch.
        """
        if field in self._cache:
            return self._cache[field]

        # Import here to avoid circular imports at module load time
        from src.rag.vector_store import vector_store

        try:
            results = vector_store._collection.get(include=["metadatas"])
            values: List[str] = []
            seen: Set[str] = set()
            for meta in results.get("metadatas", []):
                val = meta.get(field, "")
                if val and val not in seen:
                    seen.add(val)
                    values.append(val)
            self._cache[field] = values
            logger.debug(
                "EntityResolver: loaded %d distinct values for field '%s'",
                len(values), field,
            )
        except Exception as exc:
            logger.warning("EntityResolver: failed to load field '%s': %s", field, exc)
            self._cache[field] = []

        return self._cache[field]

    def invalidate_cache(self, field: Optional[str] = None) -> None:
        """
        Invalidate the cached values for a field (or all fields).
        Call after re-ingestion so the resolver picks up new metadata.
        """
        if field:
            self._cache.pop(field, None)
        else:
            self._cache.clear()
        logger.info("EntityResolver: cache invalidated (field=%s)", field or "all")


# Module-level singleton
entity_resolver = EntityResolver()
