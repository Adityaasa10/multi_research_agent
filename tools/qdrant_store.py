"""QdrantDB vector store wrapper.

Handles embedding generation via sentence-transformers and
storage/retrieval of research chunks in a local Qdrant instance.
"""

import os
import uuid
import logging
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
)
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Constants
COLLECTION_NAME = "research_chunks"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Module-level singletons (lazy-initialised)
_qdrant_client: Optional[QdrantClient] = None
_embedding_model: Optional[SentenceTransformer] = None


def get_qdrant_client() -> QdrantClient:
    """Get or create a QdrantDB client singleton."""
    global _qdrant_client
    if _qdrant_client is None:
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", "6333"))
        _qdrant_client = QdrantClient(host=host, port=port)
        logger.info(f"Connected to QdrantDB at {host}:{port}")
    return _qdrant_client


def get_embedding_model() -> SentenceTransformer:
    """Get or create the sentence-transformer embedding model singleton."""
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded successfully")
    return _embedding_model


def ensure_collection() -> None:
    """Create the research_chunks collection if it doesn't already exist."""
    client = get_qdrant_client()

    collections = client.get_collections().collections
    existing_names = [c.name for c in collections]

    if COLLECTION_NAME not in existing_names:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Created QdrantDB collection: {COLLECTION_NAME}")
    else:
        logger.info(f"QdrantDB collection '{COLLECTION_NAME}' already exists")


def embed_text(text: str) -> List[float]:
    """Generate an embedding vector for the given text."""
    model = get_embedding_model()
    embedding = model.encode(text)
    return embedding.tolist()


def store_chunk(
    summary: str,
    source_url: str,
    source_title: str,
    sub_question: str,
) -> str:
    """Embed and store a research chunk in QdrantDB.

    Args:
        summary: The summarised text to embed and store.
        source_url: URL of the original source.
        source_title: Title of the original source.
        sub_question: The sub-question this chunk relates to.

    Returns:
        The UUID of the stored point.
    """
    client = get_qdrant_client()
    embedding = embed_text(summary)
    point_id = str(uuid.uuid4())

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "summary": summary,
                    "source_url": source_url,
                    "source_title": source_title,
                    "sub_question": sub_question,
                },
            )
        ],
    )

    logger.info(f"Stored chunk in QdrantDB: {point_id} (source: {source_url})")
    return point_id


def retrieve_similar(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """Retrieve the most similar chunks from QdrantDB using semantic search.

    Args:
        query: The query text to search for similar chunks.
        top_k: Maximum number of results to return.

    Returns:
        List of dicts with keys: summary, source_url, source_title, sub_question, score.
    """
    client = get_qdrant_client()
    query_embedding = embed_text(query)

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding,
        limit=top_k,
    )

    chunks = []
    for hit in results:
        chunks.append({
            "summary": hit.payload.get("summary", ""),
            "source_url": hit.payload.get("source_url", ""),
            "source_title": hit.payload.get("source_title", ""),
            "sub_question": hit.payload.get("sub_question", ""),
            "score": hit.score,
        })

    logger.info(f"Retrieved {len(chunks)} similar chunks for query: '{query[:50]}...'")
    return chunks


def reset_collection() -> None:
    """Delete and recreate the collection. Useful for testing."""
    client = get_qdrant_client()

    collections = client.get_collections().collections
    existing_names = [c.name for c in collections]

    if COLLECTION_NAME in existing_names:
        client.delete_collection(collection_name=COLLECTION_NAME)
        logger.info(f"Deleted QdrantDB collection: {COLLECTION_NAME}")

    ensure_collection()
