"""Unit tests for the Planner Agent."""

import json
from unittest.mock import patch, MagicMock
import pytest

from agents.planner import planner_node, _parse_sub_questions


class TestParseSubQuestions:
    """Test the sub-question parsing logic."""

    def test_parse_valid_json_list(self):
        """Direct JSON list should parse correctly."""
        content = '["What is AI?", "How does AI work?", "What are AI applications?"]'
        result = _parse_sub_questions(content)
        assert len(result) == 3
        assert result[0] == "What is AI?"

    def test_parse_json_in_code_block(self):
        """JSON wrapped in markdown code block should be extracted."""
        content = '''Here are the sub-questions:
```json
["What is AI?", "How does AI impact healthcare?"]
```'''
        result = _parse_sub_questions(content)
        assert len(result) == 2
        assert "What is AI?" in result

    def test_parse_newline_fallback(self):
        """Non-JSON response should fall back to line splitting."""
        content = """1. What is the history of quantum computing?
2. How do quantum computers differ from classical computers?
3. What are practical applications of quantum computing?
4. What are the current challenges in quantum computing?"""
        result = _parse_sub_questions(content)
        assert len(result) == 4

    def test_parse_single_line_fallback(self):
        """Single line non-JSON should return as a single question."""
        content = "Tell me about AI"
        result = _parse_sub_questions(content)
        assert len(result) == 1

    def test_parse_json_with_extra_text(self):
        """JSON array embedded in extra text should be extracted."""
        content = 'Sure! Here are the questions: ["Q1?", "Q2?", "Q3?", "Q4?"] Hope this helps!'
        result = _parse_sub_questions(content)
        assert len(result) == 4


class TestPlannerNode:
    """Test the planner_node function."""

    @patch("agents.planner.ChatGroq")
    def test_planner_returns_sub_questions(self, mock_groq_class):
        """Planner should return sub-questions from LLM response."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm

        mock_response = MagicMock()
        mock_response.content = json.dumps([
            "What is the impact of AI on diagnosis?",
            "How is AI used in drug discovery?",
            "What are the ethical concerns of AI in healthcare?",
            "What is the future of AI in healthcare?",
        ])
        mock_llm.invoke.return_value = mock_response

        state = {"query": "Impact of AI on healthcare"}
        result = planner_node(state)

        assert "sub_questions" in result
        assert len(result["sub_questions"]) == 4
        assert all(isinstance(q, str) for q in result["sub_questions"])

    @patch("agents.planner.ChatGroq")
    def test_planner_fallback_on_error(self, mock_groq_class):
        """On LLM failure, planner should return the original query."""
        mock_llm = MagicMock()
        mock_groq_class.return_value = mock_llm
        mock_llm.invoke.side_effect = Exception("API error")

        state = {"query": "Impact of AI on healthcare"}
        result = planner_node(state)

        assert "sub_questions" in result
        assert len(result["sub_questions"]) == 1
        assert result["sub_questions"][0] == "Impact of AI on healthcare"
