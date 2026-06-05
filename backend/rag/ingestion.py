"""
ingestion.py — Document ingestion pipeline
Supports: PDF files, URLs/websites, plain text
"""

import io
import uuid
import logging
from typing import Optional
from datetime import datetime

import pdfplumber
import requests
from bs4 import BeautifulSoup
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

from ..config import settings

logger = logging.getLogger(__name__)


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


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


def ingest_pdf(file_bytes: bytes, filename: str) -> dict:
    """
    Extract text from a PDF file page-by-page and store chunks in the vector DB.

    Args:
        file_bytes: Raw PDF binary content
        filename: Original filename for metadata

    Returns:
        dict with status and ingestion stats
    """
    logger.info(f"Ingesting PDF: {filename}")
    doc_id = str(uuid.uuid4())
    ingested_at = datetime.utcnow().isoformat()

    raw_docs: list[Document] = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        total_pages = len(pdf.pages)
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            if not text or not text.strip():
                continue
            raw_docs.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        "source": filename,
                        "source_type": "pdf",
                        "page": page_num + 1,
                        "total_pages": total_pages,
                        "doc_id": doc_id,
                        "ingested_at": ingested_at,
                    },
                )
            )

    if not raw_docs:
        return {"status": "warning", "message": "No extractable text found in PDF", "source": filename}

    splitter = get_text_splitter()
    split_docs = splitter.split_documents(raw_docs)

    vectorstore = get_vectorstore()
    vectorstore.add_documents(split_docs)

    logger.info(f"PDF ingested: {len(split_docs)} chunks from {total_pages} pages")
    return {
        "status": "success",
        "source": filename,
        "source_type": "pdf",
        "doc_id": doc_id,
        "pages": total_pages,
        "chunks_ingested": len(split_docs),
        "ingested_at": ingested_at,
    }


def ingest_url(url: str, custom_title: Optional[str] = None) -> dict:
    """
    Scrape a webpage, extract clean text, and store in the vector DB.

    Args:
        url: Target URL to scrape
        custom_title: Optional override for the document title

    Returns:
        dict with status and ingestion stats
    """
    logger.info(f"Ingesting URL: {url}")
    doc_id = str(uuid.uuid4())
    ingested_at = datetime.utcnow().isoformat()

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; KnowledgeGPT/1.0; +https://github.com/your-org/knowledgegpt)"
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch URL {url}: {e}")
        raise ValueError(f"Could not fetch URL: {str(e)}")

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove boilerplate elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe"]):
        tag.decompose()

    # Extract title
    title_tag = soup.find("title")
    title = custom_title or (title_tag.get_text(strip=True) if title_tag else url)

    # Extract main content (prefer <main>, <article>, then fallback to <body>)
    content_tag = soup.find("main") or soup.find("article") or soup.find("body")
    raw_text = content_tag.get_text(separator="\n", strip=True) if content_tag else soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)

    if not clean_text:
        return {"status": "warning", "message": "No extractable content from URL", "source": url}

    splitter = get_text_splitter()
    splits = splitter.split_text(clean_text)

    docs = [
        Document(
            page_content=chunk,
            metadata={
                "source": url,
                "source_type": "website",
                "title": title,
                "doc_id": doc_id,
                "ingested_at": ingested_at,
            },
        )
        for chunk in splits
    ]

    vectorstore = get_vectorstore()
    vectorstore.add_documents(docs)

    logger.info(f"URL ingested: {len(docs)} chunks from {url}")
    return {
        "status": "success",
        "source": url,
        "source_type": "website",
        "title": title,
        "doc_id": doc_id,
        "chunks_ingested": len(docs),
        "ingested_at": ingested_at,
    }


def ingest_text(content: str, title: str, source_label: str = "manual") -> dict:
    """
    Ingest raw plain text content directly.

    Args:
        content: The text content to ingest
        title: Human-readable title for this document
        source_label: Identifier label for the source

    Returns:
        dict with status and ingestion stats
    """
    doc_id = str(uuid.uuid4())
    ingested_at = datetime.utcnow().isoformat()

    splitter = get_text_splitter()
    splits = splitter.split_text(content)

    docs = [
        Document(
            page_content=chunk,
            metadata={
                "source": source_label,
                "source_type": "text",
                "title": title,
                "doc_id": doc_id,
                "ingested_at": ingested_at,
            },
        )
        for chunk in splits
    ]

    vectorstore = get_vectorstore()
    vectorstore.add_documents(docs)

    return {
        "status": "success",
        "source": source_label,
        "source_type": "text",
        "title": title,
        "doc_id": doc_id,
        "chunks_ingested": len(docs),
        "ingested_at": ingested_at,
    }
