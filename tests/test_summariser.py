"""Unit tests for the Summariser Agent."""

from unittest.mock import patch, MagicMock
import pytest

from agents.summariser import summariser_node


class TestSummariserNode:
    """Test the summariser_node function."""

    @patch("agents.summariser.store_chunk")
    @patch("agents.summariser.ensure_collection")
    @patch("agents.summariser.ChatGroq")
    def test_summariser_processes_all_results(
        self, mock_groq_class, mock_ensure, mock_store
    ):
        """Summariser should generate a summary for each search result."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = "This is a concise summary of the content."
        mock_llm.invoke.return_value = mock_response

        mock_store.return_value = "test-uuid"

        state = {
            "search_results": [
                {
                    "title": "AI Article 1",
                    "url": "https://example.com/1",
                    "content": "Long content about AI...",
                    "sub_question": "What is AI?",
                },
                {
                    "title": "AI Article 2",
                    "url": "https://example.com/2",
                    "content": "Another article about AI...",
                    "sub_question": "What is AI?",
                },
            ]
        }

        result = summariser_node(state)

        assert "summarised_chunks" in result
        assert len(result["summarised_chunks"]) == 2
        assert mock_llm.invoke.call_count == 2
        assert mock_store.call_count == 2

    @patch("agents.summariser.store_chunk")
    @patch("agents.summariser.ensure_collection")
    @patch("agents.summariser.ChatGroq")
    def test_summariser_skips_empty_content(
        self, mock_groq_class, mock_ensure, mock_store
    ):
        """Results with empty content should be skipped."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = "Summary text."
        mock_llm.invoke.return_value = mock_response
        mock_store.return_value = "test-uuid"

        state = {
            "search_results": [
                {
                    "title": "Empty Article",
                    "url": "https://example.com/empty",
                    "content": "",
                    "sub_question": "Q1",
                },
                {
                    "title": "Good Article",
                    "url": "https://example.com/good",
                    "content": "Actual content here",
                    "sub_question": "Q1",
                },
            ]
        }

        result = summariser_node(state)

        assert len(result["summarised_chunks"]) == 1
        assert mock_llm.invoke.call_count == 1

    @patch("agents.summariser.store_chunk")
    @patch("agents.summariser.ensure_collection")
    @patch("agents.summariser.ChatGroq")
    def test_summariser_stores_metadata(
        self, mock_groq_class, mock_ensure, mock_store
    ):
        """Each summarised chunk should contain source metadata."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = "Summary of the article."
        mock_llm.invoke.return_value = mock_response
        mock_store.return_value = "test-uuid"

        state = {
            "search_results": [
                {
                    "title": "Test Article",
                    "url": "https://example.com/test",
                    "content": "Some content",
                    "sub_question": "Test question?",
                },
            ]
        }

        result = summariser_node(state)

        chunk = result["summarised_chunks"][0]
        assert chunk["source_url"] == "https://example.com/test"
        assert chunk["source_title"] == "Test Article"
        assert chunk["sub_question"] == "Test question?"
        assert "summary" in chunk
