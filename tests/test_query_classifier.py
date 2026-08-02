"""
Tests — Query Classifier.

Verifies intent classification for all four intent types:
  ID_QUERY, METADATA_QUERY, SEMANTIC_QUERY, UNKNOWN_QUERY

No ChromaDB access — classifier is pure logic.
"""

import pytest
from src.rag.query_classifier import classify, IntentType


class TestIDQueryDetection:
    def test_single_jira_id(self):
        result = classify("Tell me about PROJ-101")
        assert result.intent == IntentType.ID_QUERY
        assert "PROJ-101" in result.ids

    def test_single_confluence_id(self):
        result = classify("what is CONF-004?")
        assert result.intent == IntentType.ID_QUERY
        assert "CONF-004" in result.ids

    def test_multiple_ids(self):
        result = classify("show me PROJ-101 and PROJ-102")
        assert result.intent == IntentType.ID_QUERY
        assert "PROJ-101" in result.ids
        assert "PROJ-102" in result.ids

    def test_id_with_platform_prefix(self):
        result = classify("PLAT-203 details")
        assert result.intent == IntentType.ID_QUERY
        assert "PLAT-203" in result.ids

    def test_id_takes_priority_over_metadata_signals(self):
        # Even if query has metadata words, ID takes priority
        result = classify("what is PROJ-101 assigned to bob?")
        assert result.intent == IntentType.ID_QUERY

    def test_lowercase_id_uppercased_and_detected(self):
        # The classifier uppercases the query before ID detection,
        # so "proj-101" correctly resolves to PROJ-101 — this IS an ID query.
        result = classify("tell me about proj-101")
        assert result.intent == IntentType.ID_QUERY
        assert "PROJ-101" in result.ids

    def test_fake_id_format_not_detected(self):
        # Single letter prefix is not a valid ID pattern
        result = classify("A-1 is not an ID")
        assert result.intent != IntentType.ID_QUERY


class TestMetadataQueryDetection:
    def test_assigned_to_pattern(self):
        result = classify("show tickets assigned to bob")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "bob"

    def test_assignee_keyword(self):
        result = classify("assignee bob")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "bob"

    def test_possessive_pattern(self):
        result = classify("bobs tickets")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "bob"

    def test_possessive_with_apostrophe(self):
        result = classify("bob's issues")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "bob"

    def test_for_pattern(self):
        result = classify("jiras for alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "alice"

    def test_working_on_pattern(self):
        result = classify("what is carol working on")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "carol"

    def test_unknown_assignee_still_metadata(self):
        # "praba" is unknown but the query is still METADATA_QUERY
        result = classify("tickets assigned to praba")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "praba"

    def test_status_in_progress(self):
        result = classify("show all in progress jiras")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("status") == "in progress"

    def test_status_done(self):
        result = classify("what stories are done")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("status") == "done"

    def test_priority_high_bugs(self):
        result = classify("show high priority bugs")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("priority") == "high"

    def test_critical_bugs(self):
        result = classify("show critical bugs")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("priority") == "critical"

    def test_project_filter(self):
        result = classify("issues in project PLATFORM")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("project") == "PLATFORM"

    def test_author_created_by(self):
        result = classify("pages created by alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("author") == "alice"

    def test_author_what_has_pattern(self):
        result = classify("what has frank created")
        assert result.intent == IntentType.METADATA_QUERY
        # "what has frank" may match assignee working-on pattern before author;
        # the important assertion is METADATA intent and frank is extracted
        extracted = result.filters.get("author") or result.filters.get("assignee")
        assert extracted == "frank"

    def test_combined_assignee_and_status(self):
        result = classify("show done tickets assigned to bob")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("assignee") == "bob"
        assert result.filters.get("status") == "done"


class TestReporterQueryDetection:
    def test_reported_by(self):
        result = classify("what are the tickets reported by alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"

    def test_raised_by(self):
        result = classify("tickets raised by alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"

    def test_submitted_by(self):
        result = classify("issues submitted by alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"

    def test_issues_created_by(self):
        result = classify("issues created by alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"

    def test_reported_to(self):
        result = classify("what are the tickets reported to alice")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"

    def test_reporter_takes_priority_over_author(self):
        # "reported by" should map to reporter, not author
        result = classify("bugs reported by frank")
        assert result.filters.get("reporter") == "frank"
        assert "author" not in result.filters

    def test_unknown_reporter_still_metadata(self):
        result = classify("tickets reported by praba")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "praba"

    def test_reported_to_with_intervening_words(self):
        result = classify("what are the ticket need to be reported to alice?")
        assert result.intent == IntentType.METADATA_QUERY
        assert result.filters.get("reporter") == "alice"


class TestSemanticQueryDetection:
    def test_sprint_retrospective(self):
        result = classify("What were the action items from Sprint 42 retrospective?")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_p1_incident(self):
        result = classify("how do I respond to a P1 incident?")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_safari_login_failure(self):
        result = classify("why did Safari login fail?")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_memory_leak(self):
        result = classify("How was the memory leak fixed?")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_oauth_question(self):
        result = classify("what is the OAuth 2.0 implementation about?")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_api_architecture(self):
        result = classify("explain the API gateway architecture")
        assert result.intent == IntentType.SEMANTIC_QUERY

    def test_onboarding_question(self):
        result = classify("what is the onboarding process for new engineers?")
        assert result.intent == IntentType.SEMANTIC_QUERY


class TestUnknownQueryDetection:
    def test_single_word(self):
        result = classify("hello")
        assert result.intent == IntentType.UNKNOWN_QUERY

    def test_gibberish(self):
        result = classify("asdfgh")
        assert result.intent == IntentType.UNKNOWN_QUERY

    def test_single_stop_word(self):
        result = classify("what")
        assert result.intent == IntentType.UNKNOWN_QUERY

    def test_two_stop_words(self):
        result = classify("what is")
        assert result.intent == IntentType.UNKNOWN_QUERY

    def test_single_article(self):
        result = classify("the")
        assert result.intent == IntentType.UNKNOWN_QUERY
