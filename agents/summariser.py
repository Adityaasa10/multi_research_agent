"""Summariser Agent — Summarises search results and stores them in QdrantDB.

Input:  state["search_results"]
Output: {"summarised_chunks": List[Dict]}
"""

import logging
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from tools.qdrant_store import store_chunk, ensure_collection
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

SUMMARISER_PROMPT = """You are a research summariser. Summarise the following content into 2-3 clear, factual sentences that capture the key information. Preserve any specific data, statistics, or claims.

Content from "{title}":
{content}

Return ONLY the summary, no other text."""


def summariser_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Summarise each search result and store in QdrantDB.

    Args:
        state: The shared ResearchState with "search_results" key.

    Returns:
        Dict with "summarised_chunks" key containing list of summary dicts.
    """
    search_results = state["search_results"]
    logger.info(f"Summariser: Processing {len(search_results)} search results")

    # Ensure QdrantDB collection exists
    ensure_collection()

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
    summarised_chunks: List[Dict[str, Any]] = []

    for i, result in enumerate(search_results, 1):
        title = result.get("title", "Unknown")
        content = result.get("content", "")
        url = result.get("url", "")
        sub_question = result.get("sub_question", "")

        if not content.strip():
            logger.warning(f"Summariser: [{i}] Empty content for '{title}' — skipping")
            continue

        logger.info(f"Summariser: [{i}/{len(search_results)}] Summarising: '{title}'")

        try:
            prompt = SUMMARISER_PROMPT.format(title=title, content=content)
            response = llm.invoke(prompt)
            summary = response.content.strip()

            # Store in QdrantDB
            store_chunk(
                summary=summary,
                source_url=url,
                source_title=title,
                sub_question=sub_question,
            )

            summarised_chunks.append({
                "summary": summary,
                "source_url": url,
                "source_title": title,
                "sub_question": sub_question,
            })

            logger.info(f"Summariser: [{i}] Stored chunk for '{title}'")

        except Exception as e:
            logger.error(f"Summariser: [{i}] Failed to summarise '{title}': {e}")
            continue

    logger.info(f"Summariser: Produced {len(summarised_chunks)} summarised chunks")
    return {"summarised_chunks": summarised_chunks}
