"""
main.py — KnowledgeGPT FastAPI Application
Enterprise RAG-based knowledge assistant backend.
"""

import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, HttpUrl
import os

from config import settings
from rag.ingestion import ingest_pdf, ingest_url, ingest_text
from rag.chain import query_knowledge_base, get_document_list_wrapper, delete_document_wrapper, get_stats

# ─── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀 {settings.app_name} starting...")
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    yield
    logger.info(f"👋 {settings.app_name} shutting down...")


# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    description="Enterprise RAG-based knowledge assistant — query your internal documents with natural language.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    conversation_history: Optional[list[dict]] = []

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the refund policy for enterprise customers?",
                "conversation_history": [],
            }
        }


class URLIngestionRequest(BaseModel):
    url: str
    custom_title: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "url": "https://docs.example.com/policies",
                "custom_title": "Company Policies",
            }
        }


class TextIngestionRequest(BaseModel):
    content: str
    title: str
    source_label: Optional[str] = "manual-entry"


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    knowledge_base_stats: dict


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check service health and knowledge base stats."""
    stats = get_stats()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": "1.0.0",
        "knowledge_base_stats": stats,
    }


@app.post("/api/ingest/pdf", tags=["Ingestion"])
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and ingest a PDF document into the knowledge base.
    Extracts text page-by-page, splits into chunks, and stores embeddings.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported (.pdf extension required)")

    file_size = 0
    content = await file.read()
    file_size = len(content)

    if file_size > 50 * 1024 * 1024:  # 50 MB limit
        raise HTTPException(status_code=413, detail="File size exceeds 50 MB limit")

    try:
        result = ingest_pdf(content, file.filename)
    except Exception as e:
        logger.error(f"PDF ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.post("/api/ingest/url", tags=["Ingestion"])
async def ingest_website(req: URLIngestionRequest):
    """
    Scrape a webpage and ingest its content into the knowledge base.
    Extracts clean text, strips boilerplate, and stores embeddings.
    """
    try:
        result = ingest_url(req.url, req.custom_title)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"URL ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.post("/api/ingest/text", tags=["Ingestion"])
async def ingest_raw_text(req: TextIngestionRequest):
    """
    Ingest raw plain text content (e.g., pasted content, SharePoint exports).
    """
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty")

    try:
        result = ingest_text(req.content, req.title, req.source_label)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.post("/api/query", tags=["Query"])
async def query_documents(req: QueryRequest):
    """
    Query the knowledge base using natural language.
    Returns an AI-generated answer with source citations.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OpenAI API key not configured. Set OPENAI_API_KEY in .env",
        )

    try:
        result = query_knowledge_base(req.query, req.conversation_history)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail="An error occurred while processing your query")

    return result


@app.get("/api/documents", tags=["Knowledge Base"])
async def list_documents():
    """List all documents currently ingested in the knowledge base."""
    try:
        docs = get_document_list_wrapper()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"documents": docs, "total": len(docs)}


@app.delete("/api/documents", tags=["Knowledge Base"])
async def delete_document(source: str = Query(..., description="Source identifier (filename or URL)")):
    """Remove a document and all its chunks from the knowledge base."""
    try:
        result = delete_document_wrapper(source)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.get("/api/stats", tags=["Knowledge Base"])
async def knowledge_base_stats():
    """Get aggregate statistics about the knowledge base."""
    return get_stats()


# ─── Serve Frontend ───────────────────────────────────────────────────────────

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.exists(FRONTEND_DIR):
    assets_dir = os.path.join(FRONTEND_DIR, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    async def catch_all(full_path: str):
        index = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index):
            return FileResponse(index)
        raise HTTPException(status_code=404, detail="Not found")
