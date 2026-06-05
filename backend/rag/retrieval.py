"""
retrieval.py — Vector similarity search and document management
"""

import logging
from typing import Optional
from collections import defaultdict

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

from ..config import settings

logger = logging.getLogger(__name__)


def get_vectorstore() -> Chroma:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )


def retrieve_relevant_chunks(query: str, k: Optional[int] = None) -> list[dict]:
    """
    Retrieve the most relevant document chunks for a query.

    Args:
        query: User's natural language query
        k: Number of chunks to retrieve (defaults to settings.top_k_results)

    Returns:
        List of dicts with content, metadata, and relevance score
    """
    top_k = k or settings.top_k_results
    vectorstore = get_vectorstore()

    try:
        results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return []

    chunks = []
    for doc, score in results:
        chunks.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": round(score, 4),
        })

    # Filter low-relevance results (threshold: 0.3)
    chunks = [c for c in chunks if c["score"] >= 0.3]

    logger.info(f"Retrieved {len(chunks)} relevant chunks for query: '{query[:60]}...'")
    return chunks


def get_document_list() -> list[dict]:
    """
    List all unique documents currently in the knowledge base.

    Returns:
        List of document summary dicts
    """
    vectorstore = get_vectorstore()

    try:
        collection = vectorstore._collection
        results = collection.get(include=["metadatas"])
        metadatas = results.get("metadatas", [])
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        return []

    # Deduplicate by doc_id
    seen_docs: dict[str, dict] = {}
    source_counts: dict[str, int] = defaultdict(int)

    for meta in metadatas:
        doc_id = meta.get("doc_id", "unknown")
        source = meta.get("source", "unknown")
        source_counts[source] += 1

        if doc_id not in seen_docs:
            seen_docs[doc_id] = {
                "doc_id": doc_id,
                "source": source,
                "source_type": meta.get("source_type", "unknown"),
                "title": meta.get("title", source),
                "ingested_at": meta.get("ingested_at", ""),
                "pages": meta.get("total_pages"),
            }

    # Attach chunk count
    docs = []
    for doc in seen_docs.values():
        doc["chunk_count"] = source_counts[doc["source"]]
        docs.append(doc)

    docs.sort(key=lambda x: x.get("ingested_at", ""), reverse=True)
    return docs


def delete_document_by_source(source: str) -> dict:
    """
    Remove all chunks belonging to a given source from the vector DB.

    Args:
        source: The source identifier (filename or URL)

    Returns:
        dict with deletion result
    """
    vectorstore = get_vectorstore()

    try:
        collection = vectorstore._collection
        results = collection.get(where={"source": source}, include=["metadatas"])
        ids_to_delete = results.get("ids", [])

        if not ids_to_delete:
            return {"status": "not_found", "source": source, "deleted_chunks": 0}

        collection.delete(ids=ids_to_delete)
        logger.info(f"Deleted {len(ids_to_delete)} chunks for source: {source}")

        return {
            "status": "success",
            "source": source,
            "deleted_chunks": len(ids_to_delete),
        }
    except Exception as e:
        logger.error(f"Delete failed for source {source}: {e}")
        raise ValueError(f"Failed to delete document: {str(e)}")


def get_knowledge_base_stats() -> dict:
    """
    Return aggregate statistics about the knowledge base.
    """
    vectorstore = get_vectorstore()

    try:
        collection = vectorstore._collection
        results = collection.get(include=["metadatas"])
        metadatas = results.get("metadatas", [])

        total_chunks = len(metadatas)
        unique_docs = len({m.get("doc_id") for m in metadatas if m.get("doc_id")})
        source_types = defaultdict(int)
        for m in metadatas:
            source_types[m.get("source_type", "unknown")] += 1

        return {
            "total_chunks": total_chunks,
            "unique_documents": unique_docs,
            "source_types": dict(source_types),
        }
    except Exception as e:
        logger.error(f"Stats error: {e}")
        return {"total_chunks": 0, "unique_documents": 0, "source_types": {}}
