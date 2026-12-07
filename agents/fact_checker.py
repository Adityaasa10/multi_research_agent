"""Fact Checker Agent — Cross-references claims across sources.

Input:  state["summarised_chunks"]
Output: {"verified_facts": List[Dict], "flagged_claims": List[str]}
"""

import json
import logging
from typing import Dict, Any, List
from collections import defaultdict

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

FACT_CHECKER_PROMPT = """You are a fact checker. Given multiple summaries on the same topic from different sources, identify:

1. **Verified claims**: Claims that are corroborated by 2 or more sources.
2. **Flagged claims**: Claims that appear in only one source, or contradict other sources.

Summaries to check:
{summaries}

Return ONLY valid JSON with this exact structure:
{{
  "verified": [
    {{"claim": "...", "sources": ["url1", "url2"]}}
  ],
  "flagged": [
    "Claim that needs verification because..."
  ]
}}"""


def fact_checker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Cross-reference claims across sources and classify as verified or flagged.

    Groups summarised chunks by sub-question, then uses Groq LLM to
    identify which claims are corroborated vs single-source/contradictory.

    Args:
        state: The shared ResearchState with "summarised_chunks" key.

    Returns:
        Dict with "verified_facts" and "flagged_claims" keys.
    """
    chunks = state["summarised_chunks"]
    logger.info(f"Fact Checker: Analysing {len(chunks)} chunks")

    # Group chunks by sub-question
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.get("sub_question", "general")].append(chunk)

    logger.info(f"Fact Checker: Grouped into {len(grouped)} sub-question clusters")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)
    all_verified: List[Dict[str, Any]] = []
    all_flagged: List[str] = []

    for question, question_chunks in grouped.items():
        logger.info(f"Fact Checker: Checking cluster: '{question}' ({len(question_chunks)} sources)")

        # Format summaries for the prompt
        summaries_text = "\n\n".join(
            f"Source: {c['source_title']} ({c['source_url']})\n"
            f"Summary: {c['summary']}"
            for c in question_chunks
        )

        try:
            prompt = FACT_CHECKER_PROMPT.format(summaries=summaries_text)
            response = llm.invoke(prompt)
            content = response.content.strip()

            verified, flagged = _parse_fact_check_response(content)

            all_verified.extend(verified)
            all_flagged.extend(flagged)

        except Exception as e:
            logger.error(f"Fact Checker: Failed for cluster '{question}': {e}")
            # On failure, flag all claims from this cluster as unverified
            for chunk in question_chunks:
                all_flagged.append(
                    f"[Unverified — fact-check failed] {chunk['summary']}"
                )

    logger.info(
        f"Fact Checker: {len(all_verified)} verified facts, "
        f"{len(all_flagged)} flagged claims"
    )

    return {
        "verified_facts": all_verified,
        "flagged_claims": all_flagged,
    }


def _parse_fact_check_response(
    content: str,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Parse the fact checker LLM response into verified and flagged lists.

    Tries JSON parsing with fallback strategies.
    """
    # Strategy 1: Direct JSON parse
    try:
        parsed = json.loads(content)
        return _extract_from_parsed(parsed)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract JSON object from response
    try:
        start = content.index("{")
        end = content.rindex("}") + 1
        parsed = json.loads(content[start:end])
        return _extract_from_parsed(parsed)
    except (ValueError, json.JSONDecodeError):
        pass

    # Strategy 3: Return everything as flagged
    logger.warning("Fact Checker: Could not parse response, flagging all content")
    return [], [f"[Parse failure — needs manual review] {content[:200]}"]


def _extract_from_parsed(
    parsed: Dict,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Extract verified and flagged lists from parsed JSON."""
    verified = parsed.get("verified", [])
    flagged = parsed.get("flagged", [])

    # Normalise verified to list of dicts
    normalised_verified = []
    for item in verified:
        if isinstance(item, dict):
            normalised_verified.append(item)
        elif isinstance(item, str):
            normalised_verified.append({"claim": item, "sources": []})

    # Normalise flagged to list of strings
    normalised_flagged = []
    for item in flagged:
        if isinstance(item, str):
            normalised_flagged.append(item)
        elif isinstance(item, dict):
            normalised_flagged.append(item.get("claim", str(item)))

    return normalised_verified, normalised_flagged
