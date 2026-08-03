"""
Tests — Entity Resolver.

Verifies resolution of raw query values to exact ChromaDB metadata values.

Requires ChromaDB to be populated (run python -m src.rag.ingestion first).

Tests:
  - Exact local-part match (bob -> bob@example.com)
  - Case-insensitive match (BOB, Bob -> bob@example.com)
  - Partial/prefix match (bo -> bob@example.com)
  - Substring match (rab -> praba@example.com if it existed)
  - Unknown name returns None
  - Status canonical resolution
  - Priority canonical resolution
  - Project resolution
"""

import logging
import pytest

logging.disable(logging.CRITICAL)

from src.rag.entity_resolver import EntityResolver


@pytest.fixture
def resolver():
    """Fresh resolver instance per test — avoids cache bleed between tests."""
    r = EntityResolver()
    r.invalidate_cache()
    return r


class TestExactAssigneeMatch:
    def test_bob_exact(self, resolver):
        result = resolver.resolve("assignee", "bob")
        assert result == "bob@example.com"

    def test_carol_exact(self, resolver):
        result = resolver.resolve("assignee", "carol")
        assert result == "carol@example.com"

    def test_dave_exact(self, resolver):
        result = resolver.resolve("assignee", "dave")
        assert result == "dave@example.com"

    def test_eve_exact(self, resolver):
        result = resolver.resolve("assignee", "eve")
        assert result == "eve@example.com"

    def test_frank_exact(self, resolver):
        result = resolver.resolve("assignee", "frank")
        assert result == "frank@example.com"

    def test_henry_exact(self, resolver):
        result = resolver.resolve("assignee", "henry")
        assert result == "henry@example.com"

    def test_alice_as_author(self, resolver):
        # alice@example.com is stored as author/reporter, not assignee
        result = resolver.resolve("author", "alice")
        assert result == "alice@example.com"


class TestCaseInsensitiveMatch:
    def test_uppercase_bob(self, resolver):
        result = resolver.resolve("assignee", "BOB")
        assert result == "bob@example.com"

    def test_titlecase_carol(self, resolver):
        result = resolver.resolve("assignee", "Carol")
        assert result == "carol@example.com"

    def test_mixed_case_carol(self, resolver):
        result = resolver.resolve("assignee", "CaRoL")
        assert result == "carol@example.com"

    def test_uppercase_frank(self, resolver):
        result = resolver.resolve("assignee", "FRANK")
        assert result == "frank@example.com"

    def test_uppercase_alice_as_author(self, resolver):
        # alice is stored as author, not assignee
        result = resolver.resolve("author", "ALICE")
        assert result == "alice@example.com"


class TestPartialNameMatch:
    def test_prefix_bo_matches_bob(self, resolver):
        result = resolver.resolve("assignee", "bo")
        assert result == "bob@example.com"

    def test_prefix_ali_matches_alice_as_author(self, resolver):
        # alice is stored as author, not assignee
        result = resolver.resolve("author", "ali")
        assert result == "alice@example.com"

    def test_prefix_car_matches_carol(self, resolver):
        result = resolver.resolve("assignee", "car")
        assert result == "carol@example.com"

    def test_prefix_hen_matches_henry(self, resolver):
        result = resolver.resolve("assignee", "hen")
        assert result == "henry@example.com"

    def test_prefix_fr_matches_frank(self, resolver):
        result = resolver.resolve("assignee", "fr")
        assert result == "frank@example.com"


class TestUnknownAssigneeReturnsNone:
    def test_praba_unknown(self, resolver):
        result = resolver.resolve("assignee", "praba")
        assert result is None

    def test_xyz_unknown(self, resolver):
        result = resolver.resolve("assignee", "xyz")
        assert result is None

    def test_empty_string(self, resolver):
        result = resolver.resolve("assignee", "")
        assert result is None

    def test_numeric_string(self, resolver):
        result = resolver.resolve("assignee", "12345")
        assert result is None

    def test_partial_no_match(self, resolver):
        # "zz" is not a prefix or substring of any stored email local part
        result = resolver.resolve("assignee", "zz")
        assert result is None


class TestStatusResolution:
    def test_in_progress(self, resolver):
        result = resolver.resolve("status", "in progress")
        assert result == "In Progress"

    def test_done(self, resolver):
        result = resolver.resolve("status", "done")
        assert result == "Done"

    def test_closed_maps_to_done(self, resolver):
        result = resolver.resolve("status", "closed")
        assert result == "Done"

    def test_open_maps_to_todo(self, resolver):
        result = resolver.resolve("status", "open")
        assert result == "To Do"

    def test_unknown_status(self, resolver):
        result = resolver.resolve("status", "pending_review")
        assert result is None


class TestPriorityResolution:
    def test_high(self, resolver):
        result = resolver.resolve("priority", "high")
        assert result == "High"

    def test_critical(self, resolver):
        result = resolver.resolve("priority", "critical")
        assert result == "Critical"

    def test_medium(self, resolver):
        result = resolver.resolve("priority", "medium")
        assert result == "Medium"

    def test_low(self, resolver):
        result = resolver.resolve("priority", "low")
        assert result == "Low"

    def test_unknown_priority(self, resolver):
        result = resolver.resolve("priority", "urgent")
        assert result is None


class TestReporterResolution:
    def test_alice_reporter_exact(self, resolver):
        result = resolver.resolve("reporter", "alice")
        assert result == "alice@example.com"

    def test_frank_reporter_exact(self, resolver):
        result = resolver.resolve("reporter", "frank")
        assert result == "frank@example.com"

    def test_reporter_case_insensitive(self, resolver):
        result = resolver.resolve("reporter", "ALICE")
        assert result == "alice@example.com"

    def test_reporter_partial_match(self, resolver):
        result = resolver.resolve("reporter", "ali")
        assert result == "alice@example.com"

    def test_unknown_reporter_returns_none(self, resolver):
        result = resolver.resolve("reporter", "praba")
        assert result is None

    def test_unknown_reporter_xyz_returns_none(self, resolver):
        result = resolver.resolve("reporter", "xyz")
        assert result is None


class TestProjectResolution:
    def test_proj_project(self, resolver):
        result = resolver.resolve("project", "PROJ")
        assert result == "PROJ"

    def test_platform_project(self, resolver):
        result = resolver.resolve("project", "PLATFORM")
        assert result == "PLATFORM"

    def test_unknown_project(self, resolver):
        result = resolver.resolve("project", "UNKNOWN_XYZ")
        assert result is None
