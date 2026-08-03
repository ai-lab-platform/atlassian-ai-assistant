"""
Tests — Metadata creation for Jira and Confluence documents.

Verifies that loader.py captures all required metadata fields
for every document type.
"""

import pytest
from src.rag.loader import load_confluence_documents, load_jira_documents

# ── Required metadata fields per source ───────────────────────────────────

JIRA_REQUIRED_FIELDS = {
    "source", "page_id", "issue_key", "title", "project",
    "issue_type", "priority", "status", "assignee", "reporter",
    "created_date", "updated_date", "timestamp", "url",
}

CONFLUENCE_REQUIRED_FIELDS = {
    "source", "page_id", "title", "space", "parent_page",
    "author", "created_date", "updated_date", "timestamp", "url",
}


class TestJiraMetadata:
    def setup_method(self):
        self.docs = load_jira_documents()

    def test_documents_loaded(self):
        assert len(self.docs) > 0, "No Jira documents loaded"

    def test_all_required_fields_present(self):
        for doc in self.docs:
            missing = JIRA_REQUIRED_FIELDS - set(doc.metadata.keys())
            assert not missing, (
                f"Jira doc {doc.metadata.get('issue_key')} missing fields: {missing}"
            )

    def test_source_is_jira(self):
        for doc in self.docs:
            assert doc.metadata["source"] == "jira"

    def test_issue_key_matches_page_id(self):
        for doc in self.docs:
            assert doc.metadata["issue_key"] == doc.metadata["page_id"]

    def test_no_empty_critical_fields(self):
        for doc in self.docs:
            meta = doc.metadata
            assert meta["issue_key"], "issue_key is empty"
            assert meta["title"], "title is empty"
            assert meta["status"], "status is empty"

    def test_priority_values_are_valid(self):
        valid = {"High", "Medium", "Low", "Critical", ""}
        for doc in self.docs:
            priority = doc.metadata.get("priority", "")
            assert priority in valid or priority == "", (
                f"Unexpected priority value: {priority}"
            )

    def test_page_content_not_empty(self):
        for doc in self.docs:
            assert doc.page_content.strip(), (
                f"Empty page_content for {doc.metadata.get('issue_key')}"
            )


class TestConfluenceMetadata:
    def setup_method(self):
        self.docs = load_confluence_documents()

    def test_documents_loaded(self):
        assert len(self.docs) > 0, "No Confluence documents loaded"

    def test_all_required_fields_present(self):
        for doc in self.docs:
            missing = CONFLUENCE_REQUIRED_FIELDS - set(doc.metadata.keys())
            assert not missing, (
                f"Confluence doc {doc.metadata.get('page_id')} missing fields: {missing}"
            )

    def test_source_is_confluence(self):
        for doc in self.docs:
            assert doc.metadata["source"] == "confluence"

    def test_no_empty_critical_fields(self):
        for doc in self.docs:
            meta = doc.metadata
            assert meta["page_id"], "page_id is empty"
            assert meta["title"], "title is empty"

    def test_timestamp_matches_updated_date(self):
        for doc in self.docs:
            assert doc.metadata["timestamp"] == doc.metadata["updated_date"], (
                "timestamp and updated_date must be the same value"
            )

    def test_page_content_contains_title(self):
        for doc in self.docs:
            assert doc.metadata["title"] in doc.page_content, (
                f"Title not found in page_content for {doc.metadata.get('page_id')}"
            )
