"""LangGraph workflow — wires all 5 agents into a linear pipeline.

Flow: planner → search → summariser → fact_checker → report_writer → END
"""

import logging
from typing import Dict, Any

from langgraph.graph import StateGraph, END

from agents.planner import planner_node
from agents.search import search_node
from agents.summariser import summariser_node
from agents.fact_checker import fact_checker_node
from agents.report_writer import report_writer_node
from graph.state import ResearchState

logger = logging.getLogger(__name__)


def build_workflow() -> StateGraph:
    """Build and return the compiled LangGraph workflow."""

    workflow = StateGraph(ResearchState)

    # Add all agent nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("search", search_node)
    workflow.add_node("summariser", summariser_node)
    workflow.add_node("fact_checker", fact_checker_node)
    workflow.add_node("report_writer", report_writer_node)

    # Define the linear pipeline
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "search")
    workflow.add_edge("search", "summariser")
    workflow.add_edge("summariser", "fact_checker")
    workflow.add_edge("fact_checker", "report_writer")
    workflow.add_edge("report_writer", END)

    return workflow.compile()


# Pre-built compiled app for import convenience
app = build_workflow()


def run_research(query: str) -> Dict[str, Any]:
    """Run the full research pipeline for a given query.

    Args:
        query: The user's research query.

    Returns:
        The final ResearchState dict with all fields populated.
    """
    logger.info(f"Starting research pipeline for: '{query}'")

    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "search_results": [],
        "summarised_chunks": [],
        "verified_facts": [],
        "flagged_claims": [],
        "final_report": "",
    }

    result = app.invoke(initial_state)

    logger.info(f"Research pipeline completed. Report length: {len(result.get('final_report', ''))}")
    return result
