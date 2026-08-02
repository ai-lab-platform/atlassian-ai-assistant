"""
Tests — Source-specific chunking.

Verifies:
  - Jira issues produce section-named chunks (summary_context, description, etc.)
  - Confluence pages produce heading-aware chunks with section metadata
  - All chunks inherit parent metadata
  - No chunk is below MIN_CHUNK_LENGTH after merging
  - chunk_id is unique across all chunks
"""

import pytest
from src.rag.loader import load_confluence_documents, load_jira_documents
from src.rag.chunkers.jira_chunker import JiraChunker
from src.rag.chunkers.confluence_chunker import ConfluenceChunker
from src.rag.chunkers.base_chunker import MIN_CHUNK_LENGTH
from src.rag.chunker import chunk_documents


class TestJiraChunker:
    def setup_method(self):
        self.chunker = JiraChunker()
        self.docs = load_jira_documents()

    def test_produces_chunks(self):
        for doc in self.docs:
            chunks = self.chunker.chunk(doc)
            assert len(chunks) >= 1, (
                f"No chunks produced for {doc.metadata.get('issue_key')}"
            )

    def test_first_chunk_is_summary_context(self):
        for doc in self.docs:
            chunks = self.chunker.chunk(doc)
            assert chunks[0].metadata["section"] == "summary_context", (
                f"First chunk section should be summary_context for {doc.metadata.get('issue_key')}"
            )

    def test_chunks_inherit_parent_metadata(self):
        required = {"source", "page_id", "issue_key", "title", "assignee", "status"}
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                missing = required - set(chunk.metadata.keys())
                assert not missing, (
                    f"Chunk {chunk.metadata.get('chunk_id')} missing: {missing}"
                )

    def test_chunk_ids_are_unique(self):
        all_chunks = []
        for doc in self.docs:
            all_chunks.extend(self.chunker.chunk(doc))
        ids = [c.metadata["chunk_id"] for c in all_chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk_ids found in Jira chunks"

    def test_no_chunk_below_min_length(self):
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                assert len(chunk.page_content) >= MIN_CHUNK_LENGTH, (
                    f"Chunk {chunk.metadata.get('chunk_id')} is too short: "
                    f"{len(chunk.page_content)} chars"
                )

    def test_section_field_present_on_all_chunks(self):
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                assert "section" in chunk.metadata
                assert chunk.metadata["section"]

    def test_issue_key_in_chunk_id(self):
        for doc in self.docs:
            issue_key = doc.metadata["issue_key"]
            for chunk in self.chunker.chunk(doc):
                assert issue_key in chunk.metadata["chunk_id"], (
                    f"issue_key {issue_key} not in chunk_id {chunk.metadata['chunk_id']}"
                )


class TestConfluenceChunker:
    def setup_method(self):
        self.chunker = ConfluenceChunker()
        self.docs = load_confluence_documents()

    def test_produces_chunks(self):
        for doc in self.docs:
            chunks = self.chunker.chunk(doc)
            assert len(chunks) >= 1, (
                f"No chunks produced for {doc.metadata.get('page_id')}"
            )

    def test_chunks_inherit_parent_metadata(self):
        required = {"source", "page_id", "title", "space", "author"}
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                missing = required - set(chunk.metadata.keys())
                assert not missing, (
                    f"Chunk {chunk.metadata.get('chunk_id')} missing: {missing}"
                )

    def test_section_field_present_on_all_chunks(self):
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                assert "section" in chunk.metadata
                assert chunk.metadata["section"]

    def test_chunk_ids_are_unique(self):
        all_chunks = []
        for doc in self.docs:
            all_chunks.extend(self.chunker.chunk(doc))
        ids = [c.metadata["chunk_id"] for c in all_chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk_ids found in Confluence chunks"

    def test_no_chunk_below_min_length(self):
        for doc in self.docs:
            for chunk in self.chunker.chunk(doc):
                assert len(chunk.page_content) >= MIN_CHUNK_LENGTH, (
                    f"Chunk {chunk.metadata.get('chunk_id')} too short: "
                    f"{len(chunk.page_content)} chars"
                )

    def test_chunk_text_has_title_and_section_prefix(self):
        """Every Confluence chunk must start with 'Title:' and 'Section:' prefix."""
        for doc in self.docs:
            page_title = doc.metadata["title"]
            for chunk in self.chunker.chunk(doc):
                assert chunk.page_content.startswith("Title:"), (
                    f"Chunk {chunk.metadata.get('chunk_id')} missing 'Title:' prefix"
                )
                assert "Section:" in chunk.page_content, (
                    f"Chunk {chunk.metadata.get('chunk_id')} missing 'Section:' prefix"
                )
                assert page_title in chunk.page_content, (
                    f"Page title '{page_title}' not found in chunk {chunk.metadata.get('chunk_id')}"
                )

    def test_no_title_only_chunks(self):
        """No chunk should contain only a title/heading with no body content."""
        for doc in self.docs:
            page_title = doc.metadata["title"]
            for chunk in self.chunker.chunk(doc):
                # Strip the prefix lines and check body is non-empty
                lines = chunk.page_content.split("\n")
                # Find the blank line separating prefix from body
                body_lines = []
                past_prefix = False
                for line in lines:
                    if past_prefix:
                        body_lines.append(line)
                    elif line.strip() == "":
                        past_prefix = True
                body = "\n".join(body_lines).strip()
                assert body, (
                    f"Chunk {chunk.metadata.get('chunk_id')} has no body content after prefix"
                )


class TestChunkDispatcher:
    def test_dispatcher_routes_correctly(self):
        all_docs = load_jira_documents() + load_confluence_documents()
        chunks = chunk_documents(all_docs)
        assert len(chunks) > 0

    def test_all_chunks_have_chunk_id(self):
        all_docs = load_jira_documents() + load_confluence_documents()
        for chunk in chunk_documents(all_docs):
            assert "chunk_id" in chunk.metadata

    def test_all_chunk_ids_unique_across_sources(self):
        all_docs = load_jira_documents() + load_confluence_documents()
        chunks = chunk_documents(all_docs)
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk_ids across Jira + Confluence"
