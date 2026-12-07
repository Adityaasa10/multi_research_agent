"""Report Writer Agent — Synthesises verified facts into a structured markdown report.

Input:  state["query"], state["verified_facts"], state["flagged_claims"]
        + QdrantDB retrieval for additional context
Output: {"final_report": str}
"""

import logging
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from tools.qdrant_store import retrieve_similar
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

REPORT_WRITER_PROMPT = """You are a research report writer. Using the verified facts, additional context, and flagged claims below, write a comprehensive, well-structured markdown report.

Research Query: {query}

## Verified Facts:
{verified_facts}

## Additional Context (from semantic search):
{context}

## Flagged / Uncertain Claims:
{flagged_claims}

Write the report using this EXACT structure:

# Research Report: {query}

## Executive Summary
(3-5 sentence overview of the key findings)

## Detailed Findings
(Organise findings into logical subsections. Each subsection should cover a distinct aspect of the topic. Include inline citations as [Source: title](url) where available.)

## Flagged / Uncertain Claims
(List any claims that could not be verified or that contradicted other sources. Be transparent about uncertainty.)

## Sources
(Numbered list of all unique sources referenced in the report, formatted as: 1. [Title](URL))

Write the full report now. Be thorough, factual, and well-organised."""


def report_writer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Synthesise a structured markdown report from verified facts.

    Also retrieves relevant chunks from QdrantDB for additional context.

    Args:
        state: The shared ResearchState with query, verified_facts, flagged_claims.

    Returns:
        Dict with "final_report" key containing the markdown report.
    """
    query = state["query"]
    verified_facts = state.get("verified_facts", [])
    flagged_claims = state.get("flagged_claims", [])

    logger.info(f"Report Writer: Building report for '{query}'")
    logger.info(
        f"Report Writer: {len(verified_facts)} verified facts, "
        f"{len(flagged_claims)} flagged claims"
    )

    # Retrieve additional context from QdrantDB
    try:
        context_chunks = retrieve_similar(query=query, top_k=10)
        logger.info(f"Report Writer: Retrieved {len(context_chunks)} context chunks from QdrantDB")
    except Exception as e:
        logger.warning(f"Report Writer: QdrantDB retrieval failed: {e}")
        context_chunks = []

    # Format verified facts
    verified_text = _format_verified_facts(verified_facts)

    # Format context chunks
    context_text = _format_context_chunks(context_chunks)

    # Format flagged claims
    flagged_text = _format_flagged_claims(flagged_claims)

    # Generate the report
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3, max_tokens=4096)

    try:
        prompt = REPORT_WRITER_PROMPT.format(
            query=query,
            verified_facts=verified_text,
            context=context_text,
            flagged_claims=flagged_text,
        )
        response = llm.invoke(prompt)
        report = response.content.strip()

        logger.info(f"Report Writer: Generated report ({len(report)} chars)")
        return {"final_report": report}

    except Exception as e:
        logger.error(f"Report Writer: Failed to generate report: {e}")
        # Fallback: return a basic report with the raw data
        return {"final_report": _build_fallback_report(query, verified_facts, flagged_claims)}


def _format_verified_facts(verified_facts: List[Dict[str, Any]]) -> str:
    """Format verified facts for the prompt."""
    if not verified_facts:
        return "No verified facts available."

    lines = []
    for fact in verified_facts:
        claim = fact.get("claim", str(fact))
        sources = fact.get("sources", [])
        source_text = ", ".join(sources) if sources else "source not specified"
        lines.append(f"- {claim} (Sources: {source_text})")

    return "\n".join(lines)


def _format_context_chunks(context_chunks: List[Dict[str, Any]]) -> str:
    """Format QdrantDB context chunks for the prompt."""
    if not context_chunks:
        return "No additional context available."

    lines = []
    for chunk in context_chunks:
        summary = chunk.get("summary", "")
        source_url = chunk.get("source_url", "")
        source_title = chunk.get("source_title", "")
        lines.append(f"- {summary} [Source: {source_title}]({source_url})")

    return "\n".join(lines)


def _format_flagged_claims(flagged_claims: List[str]) -> str:
    """Format flagged claims for the prompt."""
    if not flagged_claims:
        return "No flagged claims."

    return "\n".join(f"- {claim}" for claim in flagged_claims)


def _build_fallback_report(
    query: str,
    verified_facts: List[Dict[str, Any]],
    flagged_claims: List[str],
) -> str:
    """Build a minimal fallback report when LLM generation fails."""
    report = f"# Research Report: {query}\n\n"
    report += "## Executive Summary\n\n"
    report += "*Report generation encountered an error. Below is the raw data collected.*\n\n"

    report += "## Verified Facts\n\n"
    for fact in verified_facts:
        report += f"- {fact.get('claim', str(fact))}\n"

    report += "\n## Flagged / Uncertain Claims\n\n"
    for claim in flagged_claims:
        report += f"- {claim}\n"

    return report
