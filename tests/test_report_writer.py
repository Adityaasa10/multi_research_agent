"""Unit tests for the Report Writer Agent."""

from unittest.mock import patch, MagicMock
import pytest

from agents.report_writer import report_writer_node


class TestReportWriterNode:
    """Test the report_writer_node function."""

    @patch("agents.report_writer.retrieve_similar")
    @patch("agents.report_writer.ChatGroq")
    def test_report_writer_generates_report(self, mock_groq_class, mock_retrieve):
        """Report writer should produce a markdown report."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = """# Research Report: AI in Healthcare

## Executive Summary
AI is transforming healthcare in many ways.

## Detailed Findings
### Diagnosis
AI improves diagnosis accuracy. [Source: Article 1](https://example.com/1)

## Flagged / Uncertain Claims
- Some claims could not be verified.

## Sources
1. [Article 1](https://example.com/1)"""
        mock_llm.invoke.return_value = mock_response

        mock_retrieve.return_value = [
            {
                "summary": "AI helps with diagnosis",
                "source_url": "https://example.com/1",
                "source_title": "Article 1",
                "sub_question": "How does AI help diagnosis?",
                "score": 0.95,
            }
        ]

        state = {
            "query": "AI in Healthcare",
            "verified_facts": [
                {"claim": "AI improves diagnosis", "sources": ["https://example.com/1"]},
            ],
            "flagged_claims": ["Some uncertain claim"],
        }

        result = report_writer_node(state)

        assert "final_report" in result
        assert "Research Report" in result["final_report"]
        assert "Executive Summary" in result["final_report"]
        assert len(result["final_report"]) > 100

    @patch("agents.report_writer.retrieve_similar")
    @patch("agents.report_writer.ChatGroq")
    def test_report_writer_fallback_on_error(self, mock_groq_class, mock_retrieve):
        """On LLM failure, report writer should return a fallback report."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm
        mock_llm.invoke.side_effect = Exception("API error")

        mock_retrieve.return_value = []

        state = {
            "query": "Test Query",
            "verified_facts": [
                {"claim": "Fact 1", "sources": ["url1"]},
            ],
            "flagged_claims": ["Flagged 1"],
        }

        result = report_writer_node(state)

        assert "final_report" in result
        assert "Test Query" in result["final_report"]
        assert "Fact 1" in result["final_report"]
        assert "Flagged 1" in result["final_report"]

    @patch("agents.report_writer.retrieve_similar")
    @patch("agents.report_writer.ChatGroq")
    def test_report_writer_handles_qdrant_failure(self, mock_groq_class, mock_retrieve):
        """QdrantDB retrieval failure should not crash the report writer."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = "# Research Report: Test\n\n## Executive Summary\nSummary here."
        mock_llm.invoke.return_value = mock_response

        mock_retrieve.side_effect = Exception("Qdrant connection failed")

        state = {
            "query": "Test",
            "verified_facts": [],
            "flagged_claims": [],
        }

        result = report_writer_node(state)

        assert "final_report" in result
        # Should still produce a report even without QdrantDB context
        assert len(result["final_report"]) > 0
