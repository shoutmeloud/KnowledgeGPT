"""
chain.py — RAG generation pipeline
Combines retrieved context with LLM to produce cited answers.
"""

import logging
from typing import Optional

from openai import OpenAI

from ..config import settings
from .retrieval import retrieve_relevant_chunks, get_document_list, delete_document_by_source, get_knowledge_base_stats

logger = logging.getLogger(__name__)

# ─── System Prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are KnowledgeGPT, an expert enterprise knowledge assistant.

Your role is to answer questions strictly based on the provided context documents.

Rules:
1. ONLY answer based on the provided context. If the context doesn't contain enough information, clearly state that.
2. Always cite your sources by referencing the document name or URL in your answer.
3. Structure your answers clearly — use bullet points or numbered lists when appropriate.
4. If asked something outside the knowledge base, respond: "I couldn't find relevant information in the knowledge base for that query."
5. Be concise but comprehensive. Prioritize accuracy over length.
6. When multiple sources confirm the same information, mention all of them.

Format your response as clean, readable text. Do not fabricate information."""


def build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context block for the prompt."""
    if not chunks:
        return "No relevant context found."

    lines = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        source = meta.get("source", "Unknown")
        source_type = meta.get("source_type", "")
        page = meta.get("page")

        # Build source label
        if source_type == "pdf" and page:
            label = f"{source} (Page {page})"
        elif source_type == "website":
            title = meta.get("title", source)
            label = f"{title} [{source}]"
        else:
            label = source

        lines.append(f"[Source {i}: {label}]")
        lines.append(chunk["content"])
        lines.append("")

    return "\n".join(lines)


def format_sources(chunks: list[dict]) -> list[dict]:
    """Deduplicate and format source citations for the API response."""
    seen = set()
    sources = []

    for chunk in chunks:
        meta = chunk["metadata"]
        source = meta.get("source", "Unknown")

        if source in seen:
            continue
        seen.add(source)

        sources.append({
            "source": source,
            "source_type": meta.get("source_type", "unknown"),
            "title": meta.get("title", source),
            "page": meta.get("page"),
            "relevance_score": chunk["score"],
        })

    return sources


def query_knowledge_base(
    query: str,
    conversation_history: Optional[list[dict]] = None,
) -> dict:
    """
    Main RAG pipeline: retrieve context → build prompt → generate answer.

    Args:
        query: User's question
        conversation_history: Prior turns as list of {role, content} dicts

    Returns:
        dict with answer, sources, and query metadata
    """
    logger.info(f"Processing query: '{query[:80]}'")

    # 1. Retrieve relevant chunks
    chunks = retrieve_relevant_chunks(query)

    if not chunks:
        return {
            "query": query,
            "answer": (
                "I couldn't find relevant information in the knowledge base for that query. "
                "Please make sure the relevant documents have been uploaded."
            ),
            "sources": [],
            "retrieved_chunks": 0,
        }

    # 2. Build context block
    context = build_context_block(chunks)

    # 3. Build messages
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Inject prior conversation turns (last 6 messages for context window efficiency)
    if conversation_history:
        messages.extend(conversation_history[-6:])

    # Inject RAG context + current query
    messages.append({
        "role": "user",
        "content": f"""Here is the relevant context from the knowledge base:

---
{context}
---

Question: {query}

Please answer based on the above context and cite your sources.""",
    })

    # 4. Call LLM
    client = OpenAI(api_key=settings.openai_api_key)

    try:
        response = client.chat.completions.create(
            model=settings.model_name,
            messages=messages,
            temperature=0.1,          # Low temperature for factual accuracy
            max_tokens=1500,
        )
        answer = response.choices[0].message.content.strip()
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        raise ValueError(f"LLM generation failed: {str(e)}")

    # 5. Format sources
    sources = format_sources(chunks)

    logger.info(f"Answer generated — {len(sources)} unique sources cited")

    return {
        "query": query,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(chunks),
        "token_usage": usage,
    }


# ─── Re-export helpers used by main.py ──────────────────────────────────────

def get_document_list_wrapper() -> list[dict]:
    return get_document_list()


def delete_document_wrapper(source: str) -> dict:
    return delete_document_by_source(source)


def get_stats() -> dict:
    return get_knowledge_base_stats()
