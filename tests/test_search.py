"""Unit tests for the Search Agent."""

from unittest.mock import patch, MagicMock
import pytest

from agents.search import search_node


class TestSearchNode:
    """Test the search_node function."""

    @patch("agents.search.search_web")
    def test_search_returns_results(self, mock_search):
        """Search should return results for each sub-question."""
        mock_search.side_effect = [
            [
                {"title": "AI Overview", "url": "https://example.com/ai", "content": "AI content"},
                {"title": "AI Basics", "url": "https://example.com/basics", "content": "Basics"},
            ],
            [
                {"title": "ML Guide", "url": "https://example.com/ml", "content": "ML content"},
            ],
        ]

        state = {"sub_questions": ["What is AI?", "What is ML?"]}
        result = search_node(state)

        assert "search_results" in result
        assert len(result["search_results"]) == 3
        assert all("sub_question" in r for r in result["search_results"])

    @patch("agents.search.search_web")
    def test_search_deduplicates_urls(self, mock_search):
        """Results with duplicate URLs should be deduplicated."""
        mock_search.side_effect = [
            [
                {"title": "AI Overview", "url": "https://example.com/ai", "content": "Content 1"},
            ],
            [
                {"title": "AI Overview 2", "url": "https://example.com/ai", "content": "Content 2"},
                {"title": "New Result", "url": "https://example.com/new", "content": "Content 3"},
            ],
        ]

        state = {"sub_questions": ["What is AI?", "How does AI work?"]}
        result = search_node(state)

        urls = [r["url"] for r in result["search_results"]]
        assert len(urls) == len(set(urls))  # All unique
        assert len(result["search_results"]) == 2

    @patch("agents.search.search_web")
    def test_search_skips_failed_queries(self, mock_search):
        """Failed sub-question searches should be skipped, not abort pipeline."""
        mock_search.side_effect = [
            [],  # First query fails (returns empty)
            [
                {"title": "Result", "url": "https://example.com/r", "content": "Content"},
            ],
        ]

        state = {"sub_questions": ["Failing query", "Working query"]}
        result = search_node(state)

        assert "search_results" in result
        assert len(result["search_results"]) == 1
        assert result["search_results"][0]["sub_question"] == "Working query"

    @patch("agents.search.search_web")
    def test_search_all_fail_returns_empty(self, mock_search):
        """If all searches fail, return empty results list."""
        mock_search.return_value = []

        state = {"sub_questions": ["Q1", "Q2"]}
        result = search_node(state)

        assert "search_results" in result
        assert len(result["search_results"]) == 0
