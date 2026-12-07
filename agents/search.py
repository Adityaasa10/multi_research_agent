"""Search Agent — Searches the web for each sub-question using Tavily.

Input:  state["sub_questions"]
Output: {"search_results": List[Dict]}
"""

import logging
from typing import Dict, Any, List

from tools.tavily_search import search_web
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Search the web for each sub-question and collect deduplicated results.

    On failure for any sub-question, logs a warning and skips it.

    Args:
        state: The shared ResearchState with "sub_questions" key.

    Returns:
        Dict with "search_results" key containing flat list of result dicts.
    """
    sub_questions = state["sub_questions"]
    logger.info(f"Search: Processing {len(sub_questions)} sub-questions")

    all_results: List[Dict[str, Any]] = []
    seen_urls: set = set()

    for i, question in enumerate(sub_questions, 1):
        logger.info(f"Search: [{i}/{len(sub_questions)}] Searching: '{question}'")

        results = search_web(query=question, max_results=3)

        if not results:
            logger.warning(f"Search: No results for sub-question: '{question}' — skipping")
            continue

        for result in results:
            url = result.get("url", "")

            # Deduplicate by URL
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append({
                    "title": result.get("title", ""),
                    "url": url,
                    "content": result.get("content", ""),
                    "sub_question": question,
                })

    logger.info(
        f"Search: Collected {len(all_results)} unique results "
        f"(deduplicated from {len(sub_questions)} queries)"
    )

    return {"search_results": all_results}
