"""
Comprehensive Jira RAG retrieval validation.

Covers end-to-end scenarios across:
  - Query classification (intent + filter extraction)
  - Entity resolution (name -> email)
  - Metadata filtering (assignee, reporter, status, priority, project, issue_type)
  - No-fallback guard for unresolved structured queries
  - Semantic search still works for knowledge questions
  - Field isolation (assignee != reporter)

Requires ChromaDB to be populated (run python -m src.rag.ingestion first).

Sample data ground truth
------------------------
PROJ-101  Epic    In Progress  High      assignee=bob@example.com    reporter=alice@example.com
PROJ-102  Story   Done         High      assignee=bob@example.com    reporter=alice@example.com
PROJ-103  Bug     Done         High      assignee=eve@example.com    reporter=carol@example.com
PROJ-104  Task    Done         Medium    assignee=dave@example.com   reporter=alice@example.com
PROJ-105  Story   In Progress  High      assignee=carol@example.com  reporter=alice@example.com
PLAT-201  Epic    In Progress  High      assignee=frank@example.com  reporter=grace@example.com
PLAT-202  Story   Done         High      assignee=frank@example.com  reporter=grace@example.com
PLAT-203  Bug     Done         Critical  assignee=henry@example.com  reporter=frank@example.com
"""

import logging
import pytest

logging.disable(logging.CRITICAL)

from src.rag.query_classifier import classify, IntentType
from src.rag.entity_resolver import EntityResolver
from src.rag.retriever import retrieve


def _page_ids(chunks):
    return {c.page_id for c in chunks}


def _meta(chunks, field):
    return {c.metadata.get(field) for c in chunks}


@pytest.fixture
def resolver():
    r = EntityResolver()
    r.invalidate_cache()
    return r


# ══════════════════════════════════════════════════════════════════════════════
# 1. Assignee Queries
# ══════════════════════════════════════════════════════════════════════════════

class TestAssigneeClassification:
    def test_assigned_to_bob_intent(self):
        r = classify("what are the jira tickets assigned to bob")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("assignee") == "bob"

    def test_assigned_to_bob_uppercase_intent(self):
        r = classify("tickets assigned to BOB")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("assignee") == "bob"

    def test_assigned_to_unknown_is_still_metadata(self):
        r = classify("tickets assigned to praba")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("assignee") == "praba"

    def test_assigned_to_frank_intent(self):
        r = classify("tickets assigned to frank")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("assignee") == "frank"


class TestAssigneeEntityResolution:
    def test_bob_resolves(self, resolver):
        assert resolver.resolve("assignee", "bob") == "bob@example.com"

    def test_bob_uppercase_resolves(self, resolver):
        assert resolver.resolve("assignee", "BOB") == "bob@example.com"

    def test_frank_resolves_as_assignee(self, resolver):
        assert resolver.resolve("assignee", "frank") == "frank@example.com"

    def test_praba_does_not_resolve(self, resolver):
        assert resolver.resolve("assignee", "praba") is None

    def test_alice_not_an_assignee(self, resolver):
        # alice is reporter/author only — must not resolve as assignee
        assert resolver.resolve("assignee", "alice") is None


class TestAssigneeRetrieval:
    def test_bob_returns_proj101_proj102(self):
        chunks = retrieve("what are the jira tickets assigned to bob")
        assert len(chunks) > 0
        ids = _page_ids(chunks)
        assert "PROJ-101" in ids
        assert "PROJ-102" in ids
        assert all(c.metadata.get("assignee") == "bob@example.com" for c in chunks)

    def test_bob_uppercase_same_result(self):
        chunks = retrieve("tickets assigned to BOB")
        assert _page_ids(chunks) == {"PROJ-101", "PROJ-102"}
        assert all(c.metadata.get("assignee") == "bob@example.com" for c in chunks)

    def test_unknown_assignee_returns_empty(self):
        chunks = retrieve("tickets assigned to praba")
        assert chunks == []

    def test_unknown_assignee_no_semantic_fallback(self):
        # Must not return Confluence pages or unrelated Jira tickets
        chunks = retrieve("what are the Jira tickets assigned to praba")
        assert chunks == []
        assert not any(c.source == "confluence" for c in chunks)

    def test_frank_assignee_returns_plat_tickets(self):
        chunks = retrieve("tickets assigned to frank")
        assert len(chunks) > 0
        ids = _page_ids(chunks)
        assert "PLAT-201" in ids
        assert "PLAT-202" in ids
        assert all(c.metadata.get("assignee") == "frank@example.com" for c in chunks)

    def test_frank_assignee_does_not_return_reporter_matches(self):
        # frank is reporter of PLAT-203 but NOT assignee — must not appear
        chunks = retrieve("tickets assigned to frank")
        ids = _page_ids(chunks)
        assert "PLAT-203" not in ids


# ══════════════════════════════════════════════════════════════════════════════
# 2. Reporter Queries
# ══════════════════════════════════════════════════════════════════════════════

class TestReporterClassification:
    def test_reported_by(self):
        r = classify("tickets reported by alice")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_raised_by(self):
        r = classify("tickets raised by alice")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_created_by(self):
        r = classify("issues created by alice")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_submitted_by(self):
        r = classify("tickets submitted by alice")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_reported_to(self):
        r = classify("what are the tickets reported to alice")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_reported_to_with_intervening_words(self):
        r = classify("what are the ticket need to be reported to alice?")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "alice"

    def test_unknown_reporter_still_metadata(self):
        r = classify("tickets reported by xyz")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("reporter") == "xyz"

    def test_reporter_not_captured_as_assignee(self):
        r = classify("tickets reported by alice")
        assert "assignee" not in r.filters


class TestReporterEntityResolution:
    def test_alice_resolves_as_reporter(self, resolver):
        assert resolver.resolve("reporter", "alice") == "alice@example.com"

    def test_alice_uppercase_resolves(self, resolver):
        assert resolver.resolve("reporter", "ALICE") == "alice@example.com"

    def test_alice_partial_resolves(self, resolver):
        assert resolver.resolve("reporter", "ali") == "alice@example.com"

    def test_frank_resolves_as_reporter(self, resolver):
        assert resolver.resolve("reporter", "frank") == "frank@example.com"

    def test_praba_does_not_resolve(self, resolver):
        assert resolver.resolve("reporter", "praba") is None

    def test_xyz_does_not_resolve(self, resolver):
        assert resolver.resolve("reporter", "xyz") is None


class TestReporterRetrieval:
    def test_alice_reporter_returns_four_tickets(self):
        chunks = retrieve("tickets reported by alice")
        assert len(chunks) > 0
        ids = _page_ids(chunks)
        assert "PROJ-101" in ids
        assert "PROJ-102" in ids
        assert "PROJ-104" in ids
        assert "PROJ-105" in ids
        assert all(c.metadata.get("reporter") == "alice@example.com" for c in chunks)

    def test_raised_by_alice_same_result(self):
        chunks = retrieve("tickets raised by alice")
        assert _page_ids(chunks) == {"PROJ-101", "PROJ-102", "PROJ-104", "PROJ-105"}

    def test_submitted_by_alice_same_result(self):
        chunks = retrieve("tickets submitted by alice")
        assert _page_ids(chunks) == {"PROJ-101", "PROJ-102", "PROJ-104", "PROJ-105"}

    def test_unknown_reporter_returns_empty(self):
        chunks = retrieve("tickets reported by xyz")
        assert chunks == []

    def test_unknown_reporter_no_semantic_fallback(self):
        chunks = retrieve("issues raised by nobody_xyz")
        assert chunks == []
        assert not any(c.source == "confluence" for c in chunks)

    def test_reporter_field_isolation_from_assignee(self):
        # alice is reporter — must not return assignee-field matches
        chunks = retrieve("tickets reported by alice")
        assert all(c.metadata.get("reporter") == "alice@example.com" for c in chunks)
        assert not any(c.metadata.get("assignee") == "alice@example.com" for c in chunks)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Status Filtering
# ══════════════════════════════════════════════════════════════════════════════

class TestStatusClassification:
    def test_completed_maps_to_done(self):
        r = classify("show completed jira tickets")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("status") == "completed"

    def test_open_maps_to_todo(self):
        r = classify("show open tickets")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("status") == "open"

    def test_in_progress(self):
        r = classify("show all in progress jiras")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("status") == "in progress"

    def test_done(self):
        r = classify("what stories are done")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("status") == "done"


class TestStatusEntityResolution:
    def test_completed_resolves_to_done(self, resolver):
        assert resolver.resolve("status", "completed") == "Done"

    def test_done_resolves(self, resolver):
        assert resolver.resolve("status", "done") == "Done"

    def test_open_resolves_to_todo(self, resolver):
        assert resolver.resolve("status", "open") == "To Do"

    def test_in_progress_resolves(self, resolver):
        assert resolver.resolve("status", "in progress") == "In Progress"


class TestStatusRetrieval:
    def test_completed_returns_done_tickets(self):
        chunks = retrieve("show completed jira tickets")
        assert len(chunks) > 0
        assert all(c.metadata.get("status") == "Done" for c in chunks)

    def test_done_returns_done_tickets(self):
        chunks = retrieve("what stories are done")
        assert len(chunks) > 0
        assert all(c.metadata.get("status") == "Done" for c in chunks)

    def test_in_progress_returns_correct_status(self):
        chunks = retrieve("show all in progress jiras")
        assert len(chunks) > 0
        assert all(c.metadata.get("status") == "In Progress" for c in chunks)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Priority Filtering
# ══════════════════════════════════════════════════════════════════════════════

class TestPriorityClassification:
    def test_high_priority(self):
        r = classify("show high priority tickets")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("priority") == "high"

    def test_critical_issues(self):
        r = classify("show critical issues")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("priority") == "critical"

    def test_medium_priority(self):
        r = classify("show medium priority bugs")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("priority") == "medium"


class TestPriorityEntityResolution:
    def test_high_resolves(self, resolver):
        assert resolver.resolve("priority", "high") == "High"

    def test_critical_resolves(self, resolver):
        assert resolver.resolve("priority", "critical") == "Critical"

    def test_medium_resolves(self, resolver):
        assert resolver.resolve("priority", "medium") == "Medium"


class TestPriorityRetrieval:
    def test_high_priority_returns_high_tickets(self):
        chunks = retrieve("show high priority tickets")
        assert len(chunks) > 0
        assert all(c.metadata.get("priority") == "High" for c in chunks)

    def test_critical_returns_plat203(self):
        chunks = retrieve("show critical bugs")
        assert len(chunks) > 0
        assert "PLAT-203" in _page_ids(chunks)
        assert all(c.metadata.get("priority") == "Critical" for c in chunks)

    def test_high_priority_does_not_include_critical(self):
        chunks = retrieve("show high priority tickets")
        assert not any(c.metadata.get("priority") == "Critical" for c in chunks)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Project Filtering
# ══════════════════════════════════════════════════════════════════════════════

class TestProjectClassification:
    def test_proj_project(self):
        r = classify("issues in project PROJ")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("project") == "PROJ"

    def test_platform_project(self):
        r = classify("issues in project PLATFORM")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("project") == "PLATFORM"


class TestProjectEntityResolution:
    def test_proj_resolves(self, resolver):
        assert resolver.resolve("project", "PROJ") == "PROJ"

    def test_platform_resolves(self, resolver):
        assert resolver.resolve("project", "PLATFORM") == "PLATFORM"

    def test_unknown_project_returns_none(self, resolver):
        assert resolver.resolve("project", "UNKNOWN_XYZ") is None


class TestProjectRetrieval:
    def test_proj_returns_only_proj_tickets(self):
        chunks = retrieve("issues in project PROJ")
        assert len(chunks) > 0
        ids = _page_ids(chunks)
        assert ids == {"PROJ-101", "PROJ-102", "PROJ-103", "PROJ-104", "PROJ-105"}
        assert all(c.metadata.get("project") == "PROJ" for c in chunks)

    def test_platform_returns_only_platform_tickets(self):
        chunks = retrieve("issues in project PLATFORM")
        assert len(chunks) > 0
        ids = _page_ids(chunks)
        assert ids == {"PLAT-201", "PLAT-202", "PLAT-203"}
        assert all(c.metadata.get("project") == "PLATFORM" for c in chunks)

    def test_proj_does_not_include_platform(self):
        chunks = retrieve("issues in project PROJ")
        assert not any(c.page_id.startswith("PLAT-") for c in chunks)

    def test_platform_does_not_include_proj(self):
        chunks = retrieve("issues in project PLATFORM")
        assert not any(c.page_id.startswith("PROJ-") for c in chunks)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Issue Type Filtering
# ══════════════════════════════════════════════════════════════════════════════

class TestIssueTypeClassification:
    def test_high_priority_bugs_extracts_issue_type(self):
        r = classify("show high priority bugs")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("issue_type") == "bug"
        assert r.filters.get("priority") == "high"

    def test_critical_bugs_extracts_issue_type(self):
        r = classify("show critical bugs")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("issue_type") == "bug"
        assert r.filters.get("priority") == "critical"

    def test_bugs_assigned_to_extracts_issue_type(self):
        r = classify("show bugs assigned to eve")
        assert r.intent == IntentType.METADATA_QUERY
        assert r.filters.get("issue_type") == "bug"
        assert r.filters.get("assignee") == "eve"


class TestIssueTypeRetrieval:
    def test_high_priority_bugs_returns_proj103(self):
        chunks = retrieve("show high priority bugs")
        assert len(chunks) > 0
        assert "PROJ-103" in _page_ids(chunks)
        assert all(c.metadata.get("issue_type") == "Bug" for c in chunks)
        assert all(c.metadata.get("priority") == "High" for c in chunks)

    def test_critical_bugs_returns_plat203(self):
        chunks = retrieve("show critical bugs")
        assert len(chunks) > 0
        assert "PLAT-203" in _page_ids(chunks)
        assert all(c.metadata.get("issue_type") == "Bug" for c in chunks)

    def test_bugs_assigned_to_eve(self):
        chunks = retrieve("show bugs assigned to eve")
        assert len(chunks) > 0
        assert all(c.metadata.get("assignee") == "eve@example.com" for c in chunks)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Semantic Search Validation
# ══════════════════════════════════════════════════════════════════════════════

class TestSemanticSearchStillWorks:
    def test_safari_login_failure_is_semantic(self):
        r = classify("why did Safari login fail")
        assert r.intent == IntentType.SEMANTIC_QUERY

    def test_safari_login_retrieves_proj103(self):
        chunks = retrieve("why did Safari login fail?")
        assert len(chunks) > 0
        assert "PROJ-103" in _page_ids(chunks)

    def test_memory_leak_is_semantic(self):
        r = classify("how was memory leak fixed")
        assert r.intent == IntentType.SEMANTIC_QUERY

    def test_memory_leak_retrieves_plat203(self):
        chunks = retrieve("how was memory leak fixed")
        assert len(chunks) > 0
        assert "PLAT-203" in _page_ids(chunks)

    def test_semantic_returns_source_jira_or_confluence(self):
        chunks = retrieve("what is the OAuth 2.0 implementation about?")
        assert len(chunks) > 0
        assert all(c.source in ("jira", "confluence") for c in chunks)

    def test_semantic_chunks_have_required_fields(self):
        chunks = retrieve("why did Safari login fail?")
        for c in chunks:
            assert c.chunk_id
            assert c.text
            assert c.page_id
            assert isinstance(c.score, float)


# ══════════════════════════════════════════════════════════════════════════════
# 8. No-Fallback Guard
# ══════════════════════════════════════════════════════════════════════════════

class TestNoSemanticFallback:
    def test_unknown_assignee_no_fallback(self):
        chunks = retrieve("tickets assigned to praba")
        assert chunks == []

    def test_unknown_reporter_no_fallback(self):
        chunks = retrieve("tickets reported by praba")
        assert chunks == []

    def test_unknown_assignee_no_confluence_leak(self):
        chunks = retrieve("tickets assigned to xyz")
        assert chunks == []

    def test_unknown_reporter_no_confluence_leak(self):
        chunks = retrieve("issues raised by nobody_xyz")
        assert chunks == []

    def test_structured_query_does_not_return_unrelated_docs(self):
        # praba has no tickets — must not return Sprint retrospective or incident docs
        chunks = retrieve("what are the Jira tickets assigned to praba")
        assert chunks == []
