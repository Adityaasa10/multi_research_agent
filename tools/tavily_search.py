"""Tavily search API wrapper.

Provides a simple interface for web searching with graceful error handling.
On failure, returns an empty list instead of raising — this supports the
skip-and-continue strategy for the search agent.
"""

import os
import logging
from typing import List, Dict, Any

from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def get_tavily_client() -> TavilyClient:
    """Create a Tavily client using the API key from environment."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable is not set")
    return TavilyClient(api_key=api_key)


def search_web(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Search the web using Tavily API.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (default 3).

    Returns:
        List of dicts with keys: title, url, content.
        Returns empty list on any failure.
    """
    try:
        client = get_tavily_client()
        response = client.search(query=query, max_results=max_results)

        results = []
        for item in response.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
            })

        logger.info(f"Tavily search for '{query}' returned {len(results)} results")
        return results

    except Exception as e:
        logger.warning(f"Tavily search failed for query '{query}': {e}")
        return []
