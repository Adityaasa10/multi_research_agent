"""FastAPI backend for the Multi-Agent Research Assistant.

Endpoints:
  POST /research  — runs the LangGraph pipeline, returns report
  GET  /health    — health check
"""

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from graph.workflow import run_research
from tools.qdrant_store import ensure_collection

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="A LangGraph-based multi-agent system that produces structured research reports.",
    version="1.0.0",
)

# CORS — allow Streamlit and local dev access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Models ----------

class ResearchRequest(BaseModel):
    """Request body for the /research endpoint."""
    query: str


class ResearchResponse(BaseModel):
    """Response body for the /research endpoint."""
    report: str
    sources: list
    flagged_claims: list
    sub_questions: list


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str


# ---------- Startup ----------

@app.on_event("startup")
async def startup_event():
    """Initialise resources on startup."""
    logger.info("Starting Multi-Agent Research Assistant API...")

    # Ensure QdrantDB collection exists
    try:
        ensure_collection()
        logger.info("QdrantDB collection ready")
    except Exception as e:
        logger.warning(f"Could not connect to QdrantDB on startup: {e}")
        logger.warning("QdrantDB will be initialised on first request")


# ---------- Endpoints ----------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    """Run the full research pipeline for a given query.

    This is a synchronous, blocking endpoint. The pipeline typically
    takes 30-60 seconds depending on the query complexity.
    """
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(query) > 1000:
        raise HTTPException(status_code=400, detail="Query too long (max 1000 characters)")

    logger.info(f"Received research request: '{query}'")

    try:
        # Run the full LangGraph pipeline
        result = run_research(query)

        # Extract sources from summarised chunks
        sources = []
        seen_urls = set()
        for chunk in result.get("summarised_chunks", []):
            url = chunk.get("source_url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append({
                    "title": chunk.get("source_title", ""),
                    "url": url,
                })

        response = ResearchResponse(
            report=result.get("final_report", ""),
            sources=sources,
            flagged_claims=result.get("flagged_claims", []),
            sub_questions=result.get("sub_questions", []),
        )

        logger.info(f"Research completed. Report length: {len(response.report)}")
        return response

    except Exception as e:
        logger.error(f"Research pipeline failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Research pipeline failed: {str(e)}",
        )


# ---------- Main ----------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
