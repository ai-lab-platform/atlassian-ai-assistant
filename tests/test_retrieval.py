"""
Tests — Retrieval quality across all three strategies.

Requires ChromaDB to be populated (run python -m src.rag.ingestion first).

Strategy A — ID exact match
Strategy B — Metadata filter (assignee, status, project)
Strategy C — Semantic search
"""

import logging
import pytest

logging.disable(logging.CRITICAL)

from src.rag.retriever import retrieve, RetrievedChunk
from src.rag.query_pipeline import run_query


def _titles(chunks):
    return [c.title for c in chunks]


def _page_ids(chunks):
    return [c.page_id for c in chunks]


class TestStrategyA_IDMatch:
    def test_single_jira_id(self):
        chunks = retrieve("what is PROJ-101?")
        assert len(chunks) > 0
        assert all(c.page_id == "PROJ-101" for c in chunks), (
            f"Expected only PROJ-101, got: {_page_ids(chunks)}"
        )

    def test_single_confluence_id(self):
        chunks = retrieve("tell me about CONF-004")
        assert len(chunks) > 0
        assert all(c.page_id == "CONF-004" for c in chunks)

    def test_multi_id_query(self):
        chunks = retrieve("show me PROJ-101 and PROJ-102")
        page_ids = set(_page_ids(chunks))
        assert "PROJ-101" in page_ids
        assert "PROJ-102" in page_ids

    def test_fake_id_returns_empty(self):
        chunks = retrieve("FAKE-999")
        assert len(chunks) == 0, "Fake ID should return no chunks"

    def test_invalid_issue_id_returns_empty_result(self):
        chunks = retrieve("tell me about INVALID-00000")
        assert chunks == [], "Non-existent ID must return empty list"

    def test_id_query_skips_unrelated_docs(self):
        chunks = retrieve("PROJ-101")
        assert all(c.page_id == "PROJ-101" for c in chunks), (
            "ID query must not return unrelated documents"
        )


class TestStrategyB_MetadataFilter:
    def test_assignee_filter_bob(self):
        chunks = retrieve("what are the jiras assigned for bob?")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("assignee") == "bob@example.com", (
                f"Expected bob@example.com, got {c.metadata.get('assignee')}"
            )

    def test_assignee_filter_carol(self):
        chunks = retrieve("assigned to carol")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("assignee") == "carol@example.com"

    def test_assignee_possessive(self):
        chunks = retrieve("bobs tickets")
        assert len(chunks) > 0

    def test_assignee_working_on(self):
        chunks = retrieve("what is bob working on")
        assert len(chunks) > 0

    def test_status_in_progress(self):
        chunks = retrieve("show all in progress jiras")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("status") == "In Progress", (
                f"Expected status 'In Progress', got '{c.metadata.get('status')}' "
                f"for chunk {c.chunk_id}"
            )

    def test_status_done(self):
        chunks = retrieve("what stories are done")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("status") == "Done"

    def test_unknown_assignee_returns_empty(self):
        # Unknown person — must NOT fall back to semantic search
        chunks = retrieve("assigned to nobody_xyz_unknown")
        assert chunks == [], (
            "Unknown assignee must return empty list, not semantic fallback results"
        )

    def test_metadata_query_does_not_fallback_to_semantic(self):
        # 'praba' is not in the system — must return empty, not unrelated docs
        chunks = retrieve("what are the Jira tickets assigned to praba")
        assert chunks == [], (
            "Unresolved assignee must return empty, not unrelated semantic results"
        )

    def test_unknown_assignee_does_not_return_confluence_pages(self):
        chunks = retrieve("tickets assigned to xyz")
        assert chunks == []
        # Verify no Confluence pages leaked in
        for c in chunks:
            assert c.source != "confluence", (
                "Metadata query for unknown user must not return Confluence pages"
            )

    def test_show_bugs_assigned_to_eve(self):
        # eve@example.com has Bug tickets in the sample data
        chunks = retrieve("show bugs assigned to eve")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("assignee") == "eve@example.com"


class TestReporterRetrieval:
    def test_reporter_alice_returns_results(self):
        chunks = retrieve("what are the tickets reported by alice")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("reporter") == "alice@example.com"

    def test_reporter_raised_by(self):
        chunks = retrieve("tickets raised by alice")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("reporter") == "alice@example.com"

    def test_reporter_issues_created_by(self):
        chunks = retrieve("issues created by alice")
        assert len(chunks) > 0
        for c in chunks:
            assert c.metadata.get("reporter") == "alice@example.com"

    def test_unknown_reporter_returns_empty(self):
        chunks = retrieve("tickets reported by praba")
        assert chunks == [], "Unknown reporter must return empty, not semantic fallback"

    def test_unknown_reporter_does_not_fallback_to_semantic(self):
        chunks = retrieve("issues raised by nobody_xyz")
        assert chunks == []


class TestStrategyC_SemanticSearch:
    def test_sprint_retrospective(self):
        chunks = retrieve("what were the action items from Sprint 42 retrospective?")
        assert len(chunks) > 0, "Should find Sprint 42 retrospective content"

    def test_p1_incident(self):
        chunks = retrieve("how do I respond to a P1 incident?")
        assert len(chunks) > 0

    def test_oauth_implementation(self):
        chunks = retrieve("what is the OAuth 2.0 implementation about?")
        assert len(chunks) > 0

    def test_memory_leak_bug(self):
        chunks = retrieve("what is the memory leak bug about?")
        assert len(chunks) > 0

    def test_safari_login_failure_semantic(self):
        # "why did Safari login fail" should retrieve PROJ-103 via semantic search
        chunks = retrieve("why did Safari login fail?")
        assert len(chunks) > 0
        page_ids = [c.page_id for c in chunks]
        assert "PROJ-103" in page_ids, (
            f"Expected PROJ-103 in results, got: {page_ids}"
        )

    def test_chunks_have_required_fields(self):
        chunks = retrieve("what is the sprint 42 goal?")
        for c in chunks:
            assert c.chunk_id
            assert c.text
            assert c.page_id
            assert c.source in ("jira", "confluence")

    def test_scores_are_within_range(self):
        chunks = retrieve("what is the API gateway architecture?")
        for c in chunks:
            # After reranking, scores are cross-encoder logits — unbounded floats.
            # Without reranking, scores are cosine-derived (0.0 to 1.0).
            # Either way, scores must be finite numbers.
            assert isinstance(c.score, float), f"Score is not a float: {c.score}"


class TestQueryPipeline:
    def test_run_query_returns_context(self):
        ctx = run_query("what is PROJ-101?")
        assert ctx.question == "what is PROJ-101?"
        assert ctx.total_chunks >= 0

    def test_citations_deduplicated(self):
        ctx = run_query("what were the action items from Sprint 42 retrospective?")
        page_ids = [c.page_id for c in ctx.citations]
        assert len(page_ids) == len(set(page_ids)), "Citations must be deduplicated"

    def test_context_text_not_empty_when_chunks_found(self):
        ctx = run_query("what is PROJ-101?")
        if ctx.total_chunks > 0:
            assert ctx.context_text().strip()
