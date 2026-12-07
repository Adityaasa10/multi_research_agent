"""Unit tests for the Fact Checker Agent."""

import json
from unittest.mock import patch, MagicMock
import pytest

from agents.fact_checker import fact_checker_node, _parse_fact_check_response


class TestParseFactCheckResponse:
    """Test the fact-check response parsing logic."""

    def test_parse_valid_json(self):
        """Valid JSON response should parse correctly."""
        content = json.dumps({
            "verified": [
                {"claim": "AI improves diagnosis accuracy", "sources": ["url1", "url2"]}
            ],
            "flagged": ["AI will replace all doctors by 2030"]
        })

        verified, flagged = _parse_fact_check_response(content)
        assert len(verified) == 1
        assert len(flagged) == 1
        assert verified[0]["claim"] == "AI improves diagnosis accuracy"

    def test_parse_json_in_text(self):
        """JSON embedded in surrounding text should be extracted."""
        content = '''Here's my analysis:
{
    "verified": [{"claim": "Fact 1", "sources": ["s1"]}],
    "flagged": ["Uncertain claim"]
}
That's my analysis.'''

        verified, flagged = _parse_fact_check_response(content)
        assert len(verified) == 1
        assert len(flagged) == 1

    def test_parse_failure_flags_content(self):
        """Unparseable response should result in flagged content."""
        content = "I can't determine the facts from this data."
        verified, flagged = _parse_fact_check_response(content)
        assert len(verified) == 0
        assert len(flagged) == 1
        assert "Parse failure" in flagged[0]


class TestFactCheckerNode:
    """Test the fact_checker_node function."""

    @patch("agents.fact_checker.ChatGroq")
    def test_fact_checker_groups_by_question(self, mock_groq_class):
        """Chunks should be grouped by sub-question before checking."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "verified": [{"claim": "Test claim", "sources": ["url1"]}],
            "flagged": []
        })
        mock_llm.invoke.return_value = mock_response

        state = {
            "summarised_chunks": [
                {"summary": "S1", "source_url": "u1", "source_title": "T1", "sub_question": "Q1"},
                {"summary": "S2", "source_url": "u2", "source_title": "T2", "sub_question": "Q1"},
                {"summary": "S3", "source_url": "u3", "source_title": "T3", "sub_question": "Q2"},
            ]
        }

        result = fact_checker_node(state)

        # Should have been called once per sub-question group (2 groups)
        assert mock_llm.invoke.call_count == 2
        assert "verified_facts" in result
        assert "flagged_claims" in result

    @patch("agents.fact_checker.ChatGroq")
    def test_fact_checker_handles_llm_error(self, mock_groq_class):
        """LLM failure for a group should flag all its claims as unverified."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm
        mock_llm.invoke.side_effect = Exception("API error")

        state = {
            "summarised_chunks": [
                {"summary": "Claim 1", "source_url": "u1", "source_title": "T1", "sub_question": "Q1"},
                {"summary": "Claim 2", "source_url": "u2", "source_title": "T2", "sub_question": "Q1"},
            ]
        }

        result = fact_checker_node(state)

        assert len(result["verified_facts"]) == 0
        assert len(result["flagged_claims"]) == 2
        assert all("Unverified" in claim for claim in result["flagged_claims"])
