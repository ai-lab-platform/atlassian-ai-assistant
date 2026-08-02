"""
Tests — Reranker.

Verifies:
  - Reranker loads and scores chunks
  - Output is sorted by descending score
  - top_k is respected
  - Reranker improves ordering vs raw cosine similarity
  - Empty input is handled gracefully
"""

import logging
import pytest

logging.disable(logging.CRITICAL)

from src.rag.reranker import Reranker
from src.rag.retriever import RetrievedChunk


def _make_chunk(chunk_id: str, text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source="jira",
        page_id="TEST-001",
        title="Test",
        url="",
        timestamp="",
        metadata={},
    )


class TestReranker:
    def setup_method(self):
        self.reranker = Reranker()

    def test_empty_input_returns_empty(self):
        result = self.reranker.rerank("any query", [], top_k=5)
        assert result == []

    def test_returns_at_most_top_k(self):
        chunks = [_make_chunk(f"c{i}", f"chunk text number {i}") for i in range(10)]
        result = self.reranker.rerank("test query", chunks, top_k=3)
        assert len(result) <= 3

    def test_output_sorted_by_descending_score(self):
        chunks = [
            _make_chunk("c1", "The P1 incident response requires paging the on-call engineer immediately."),
            _make_chunk("c2", "Sprint planning capacity is 60 story points for 8 engineers."),
            _make_chunk("c3", "P1 incidents must be acknowledged within 5 minutes of declaration."),
            _make_chunk("c4", "OAuth 2.0 login flow implementation assigned to Bob."),
            _make_chunk("c5", "Post-mortem must be scheduled within 48 hours of resolution."),
        ]
        result = self.reranker.rerank("how to respond to a P1 incident?", chunks, top_k=5)
        scores = [c.score for c in result]
        assert scores == sorted(scores, reverse=True), (
            f"Chunks not sorted by descending score: {scores}"
        )

    def test_reranker_promotes_relevant_chunk(self):
        """
        The chunk directly about P1 incident response should rank higher
        than an unrelated sprint planning chunk after reranking.
        """
        relevant = _make_chunk(
            "relevant",
            "P1 Incident Runbook: Acknowledge within 5 minutes, page on-call via PagerDuty.",
            score=0.55,
        )
        irrelevant = _make_chunk(
            "irrelevant",
            "Sprint 42 committed 60 story points across 8 engineers for OAuth and MFA.",
            score=0.65,  # higher cosine score but less relevant to the query
        )
        # Before reranking: irrelevant has higher cosine score
        assert irrelevant.score > relevant.score

        result = self.reranker.rerank(
            "how do I respond to a P1 incident?",
            [irrelevant, relevant],
            top_k=2,
        )
        # After reranking: relevant chunk should be first
        assert result[0].chunk_id == "relevant", (
            f"Expected 'relevant' to rank first, got '{result[0].chunk_id}' "
            f"(scores: {[c.score for c in result]})"
        )

    def test_scores_are_replaced_by_reranker_scores(self):
        """Chunk .score must be the reranker logit, not the original cosine score."""
        original_score = 0.999
        chunk = _make_chunk("c1", "Some text about Jira issues.", score=original_score)
        result = self.reranker.rerank("jira issues", [chunk], top_k=1)
        assert result[0].score != original_score, (
            "Reranker must replace the original cosine score with its own score"
        )

    def test_single_chunk_returned_as_is(self):
        chunk = _make_chunk("c1", "Only one chunk available.")
        result = self.reranker.rerank("query", [chunk], top_k=5)
        assert len(result) == 1

    def test_top_k_larger_than_input_returns_all(self):
        chunks = [_make_chunk(f"c{i}", f"text {i}") for i in range(3)]
        result = self.reranker.rerank("query", chunks, top_k=10)
        assert len(result) == 3

    def test_score_threshold_filters_low_relevance_chunks(self):
        """
        When score_threshold is set high, chunks scoring below it must be
        excluded even if they would fall within top_k.
        """
        chunks = [
            _make_chunk("c1", "P1 Incident Runbook: Acknowledge within 5 minutes, page on-call via PagerDuty."),
            _make_chunk("c2", "Sprint 42 committed 60 story points across 8 engineers."),
            _make_chunk("c3", "OAuth 2.0 login flow implementation assigned to Bob."),
        ]
        # Use a very high threshold — only the most relevant chunk should survive
        result = self.reranker.rerank(
            "how do I respond to a P1 incident?",
            chunks,
            top_k=3,
            score_threshold=5.0,  # deliberately high to force filtering
        )
        # All chunks may be filtered if none score above 5.0 — that is correct behaviour
        for c in result:
            assert c.score >= 5.0, (
                f"Chunk {c.chunk_id} with score {c.score} should have been filtered"
            )

    def test_score_threshold_minus_one_disables_filtering(self):
        """score_threshold=-1.0 must return all top_k chunks without filtering."""
        chunks = [_make_chunk(f"c{i}", f"some text about topic {i}") for i in range(5)]
        result = self.reranker.rerank("query", chunks, top_k=5, score_threshold=-1.0)
        assert len(result) == 5
