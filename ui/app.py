"""Streamlit frontend for the Multi-Agent Research Assistant.

Features:
- Research query input
- Progress indicators showing which agent is running
- Rendered markdown report
- Download button for .md file
- Clickable source links
"""

import os
import time
import threading

import streamlit as st
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------- Configuration ----------

API_URL = os.getenv("API_URL", "http://localhost:8000")
RESEARCH_ENDPOINT = f"{API_URL}/research"
HEALTH_ENDPOINT = f"{API_URL}/health"

# Agent stages for progress display
AGENT_STAGES = [
    ("🔍 Planning", "Breaking down your query into focused sub-questions..."),
    ("🌐 Searching", "Searching the web for relevant information..."),
    ("📝 Summarising", "Condensing search results into key insights..."),
    ("✅ Fact-Checking", "Cross-referencing claims across multiple sources..."),
    ("📄 Writing Report", "Synthesising findings into a structured report..."),
]

# ---------- Page Config ----------

st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ---------- Custom CSS ----------

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .stage-item {
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        border-radius: 8px;
        font-size: 0.95rem;
    }
    .stage-active {
        background-color: #1a1a2e;
        border-left: 4px solid #4CAF50;
        color: #e0e0e0;
    }
    .stage-complete {
        background-color: #0d2818;
        border-left: 4px solid #2e7d32;
        color: #81c784;
    }
    .stage-pending {
        background-color: #1a1a1a;
        border-left: 4px solid #555;
        color: #888;
    }
    .source-link {
        padding: 0.3rem 0;
    }
    .report-container {
        background-color: #0e1117;
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid #262730;
    }
    div[data-testid="stStatusWidget"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)


# ---------- Helper Functions ----------

def check_api_health() -> bool:
    """Check if the FastAPI backend is running."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def run_research_query(query: str) -> dict:
    """Send a research query to the FastAPI backend.

    Returns the response dict or raises an exception.
    """
    response = requests.post(
        RESEARCH_ENDPOINT,
        json={"query": query},
        timeout=300,  # 5 minute timeout for long research
    )
    response.raise_for_status()
    return response.json()


# ---------- Main UI ----------

def main():
    """Main Streamlit app."""

    # Header
    st.markdown("<div class='main-header'>", unsafe_allow_html=True)
    st.title("🔬 Multi-Agent Research Assistant")
    st.caption(
        "Powered by LangGraph • Groq LLM • Tavily Search • QdrantDB"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # Query input
    query = st.text_area(
        "Enter your research topic",
        placeholder="e.g., Impact of artificial intelligence on modern healthcare systems",
        height=80,
        key="research_query",
    )

    col1, col2, col3 = st.columns([1, 1, 3])

    with col1:
        generate_clicked = st.button(
            "🚀 Generate Report",
            type="primary",
            use_container_width=True,
            disabled=not query,
        )

    with col2:
        # API health indicator
        if check_api_health():
            st.success("API Online", icon="✅")
        else:
            st.error("API Offline", icon="❌")

    st.divider()

    # Research pipeline
    if generate_clicked and query:
        _run_pipeline(query.strip())

    # Show previous report if available
    elif "last_report" in st.session_state:
        _display_report(
            st.session_state["last_report"],
            st.session_state.get("last_sources", []),
            st.session_state.get("last_flagged", []),
            st.session_state.get("last_query", ""),
        )


def _run_pipeline(query: str):
    """Run the research pipeline with progress indicators."""

    # Container for progress
    progress_container = st.container()
    result_container = st.container()

    with progress_container:
        st.subheader("Pipeline Progress")

        # Create placeholders for each stage
        stage_placeholders = []
        for emoji_name, description in AGENT_STAGES:
            stage_placeholders.append(st.empty())

        # Set all stages as pending initially
        for i, (emoji_name, description) in enumerate(AGENT_STAGES):
            stage_placeholders[i].markdown(
                f"<div class='stage-item stage-pending'>⏳ {emoji_name} — {description}</div>",
                unsafe_allow_html=True,
            )

    # Run the API call in a background thread so we can animate progress
    result_holder = {"data": None, "error": None, "done": False}

    def api_call():
        try:
            result_holder["data"] = run_research_query(query)
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            result_holder["done"] = True

    thread = threading.Thread(target=api_call, daemon=True)
    thread.start()

    # Animate progress stages while waiting
    stage_duration = 8  # seconds per stage (approximate)
    current_stage = 0

    while not result_holder["done"] and current_stage < len(AGENT_STAGES):
        emoji_name, description = AGENT_STAGES[current_stage]

        # Mark current stage as active
        stage_placeholders[current_stage].markdown(
            f"<div class='stage-item stage-active'>⚙️ {emoji_name} — {description}</div>",
            unsafe_allow_html=True,
        )

        # Wait for stage duration or until done
        elapsed = 0
        while elapsed < stage_duration and not result_holder["done"]:
            time.sleep(0.5)
            elapsed += 0.5

        # Mark as complete if we're moving on
        if not result_holder["done"] or current_stage < len(AGENT_STAGES) - 1:
            stage_placeholders[current_stage].markdown(
                f"<div class='stage-item stage-complete'>✅ {emoji_name} — Complete</div>",
                unsafe_allow_html=True,
            )

        current_stage += 1

    # Wait for thread to finish if we ran out of stages
    thread.join(timeout=120)

    # Mark remaining stages as complete
    for i in range(len(AGENT_STAGES)):
        emoji_name, _ = AGENT_STAGES[i]
        stage_placeholders[i].markdown(
            f"<div class='stage-item stage-complete'>✅ {emoji_name} — Complete</div>",
            unsafe_allow_html=True,
        )

    # Display results
    with result_container:
        if result_holder["error"]:
            st.error(f"❌ Pipeline failed: {result_holder['error']}")
        elif result_holder["data"]:
            data = result_holder["data"]

            # Save to session state for persistence
            st.session_state["last_report"] = data.get("report", "")
            st.session_state["last_sources"] = data.get("sources", [])
            st.session_state["last_flagged"] = data.get("flagged_claims", [])
            st.session_state["last_query"] = query

            _display_report(
                data.get("report", ""),
                data.get("sources", []),
                data.get("flagged_claims", []),
                query,
            )


def _display_report(report: str, sources: list, flagged_claims: list, query: str):
    """Display the research report with download button and sources."""

    st.subheader("📄 Research Report")

    # Download button
    if report:
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=report,
            file_name=f"research_report_{query[:30].replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=False,
        )

    # Report content
    st.markdown(report)

    # Sources section
    if sources:
        st.divider()
        st.subheader("🔗 Sources")
        for i, source in enumerate(sources, 1):
            title = source.get("title", "Unknown")
            url = source.get("url", "#")
            st.markdown(f"{i}. [{title}]({url})")


if __name__ == "__main__":
    main()
