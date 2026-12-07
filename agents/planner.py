"""Planner Agent — Decomposes a research query into focused sub-questions.

Input:  state["query"]
Output: {"sub_questions": List[str]}
"""

import json
import logging
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

PLANNER_PROMPT = """You are a research planner. Given a research topic, generate 4 specific sub-questions that together would provide comprehensive coverage of the topic.

Each sub-question should target a distinct angle — for example: definition/background, current state, impact/implications, and future outlook.

Return ONLY a JSON list of strings. No other text, no markdown formatting.

Example output:
["What is X?", "How does X impact Y?", "What are the current challenges of X?", "What is the future outlook for X?"]

Research topic: {query}"""


def planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Decompose the user query into 3-5 focused sub-questions.

    Args:
        state: The shared ResearchState with at least a "query" key.

    Returns:
        Dict with "sub_questions" key containing a list of strings.
    """
    query = state["query"]
    logger.info(f"Planner: Decomposing query: '{query}'")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    prompt = PLANNER_PROMPT.format(query=query)

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()

        # Try to parse as JSON
        sub_questions = _parse_sub_questions(content)

        logger.info(f"Planner: Generated {len(sub_questions)} sub-questions")
        for i, sq in enumerate(sub_questions, 1):
            logger.info(f"  {i}. {sq}")

        return {"sub_questions": sub_questions}

    except Exception as e:
        logger.error(f"Planner failed: {e}")
        # Fallback: use the original query as the only sub-question
        return {"sub_questions": [query]}


def _parse_sub_questions(content: str) -> List[str]:
    """Parse sub-questions from LLM response, with fallback strategies.

    Tries JSON parsing first, then falls back to line-by-line splitting.
    """
    # Strategy 1: Direct JSON parse
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
            return parsed
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract JSON array from response (handles markdown code blocks)
    try:
        # Find the first [ and last ] to extract the JSON array
        start = content.index("[")
        end = content.rindex("]") + 1
        parsed = json.loads(content[start:end])
        if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
            return parsed
    except (ValueError, json.JSONDecodeError):
        pass

    # Strategy 3: Split by newlines and clean up
    lines = [
        line.strip().lstrip("0123456789.-) ").strip('"').strip("'")
        for line in content.split("\n")
        if line.strip() and len(line.strip()) > 10
    ]

    if lines:
        return lines

    # Last resort: return the whole content as a single question
    return [content]
