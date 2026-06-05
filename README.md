# 🧠 KnowledgeGPT — Enterprise RAG Knowledge Assistant

> **Query your internal documents, SOPs, contracts, and company knowledge using natural language — with source citations.**

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square&logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-0.2-orange?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## ✨ Overview

KnowledgeGPT is a production-ready **Retrieval-Augmented Generation (RAG)** system that lets enterprise teams query their internal knowledge base using natural language. Upload PDFs, ingest web pages, or paste text — then ask questions and get AI-generated answers **grounded in your documents**, with source citations.

### Key Features

| Feature | Description |
|---|---|
| 📄 **PDF Ingestion** | Upload PDFs, extract text page-by-page with metadata |
| 🌐 **Web Ingestion** | Scrape and index any public web page |
| 📝 **Text Ingestion** | Paste content directly (SOPs, emails, SharePoint exports) |
| 🔍 **Semantic Search** | Vector similarity search with ChromaDB |
| 🤖 **RAG Pipeline** | GPT-4o answers grounded in retrieved context |
| 📎 **Source Citations** | Every answer links back to its source documents |
| 💬 **Multi-turn Chat** | Maintains conversation history for follow-up questions |
| 🗂️ **Document Management** | List and delete ingested documents via UI or API |
| 🐳 **Docker Ready** | One-command deployment with docker-compose |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     KnowledgeGPT                         │
├──────────────────┬──────────────────────────────────────┤
│   Frontend       │           Backend (FastAPI)           │
│   (HTML/JS/CSS)  │                                       │
│                  │  ┌─────────────┐  ┌───────────────┐  │
│  ┌────────────┐  │  │  Ingestion  │  │   RAG Chain   │  │
│  │  Chat UI   │◄─┼─►│  Pipeline   │  │  (LangChain)  │  │
│  │  Doc Mgmt  │  │  │  PDF/URL/   │  │  GPT-4o       │  │
│  │  Upload    │  │  │  Text       │  │  + Citations  │  │
│  └────────────┘  │  └──────┬──────┘  └───────┬───────┘  │
│                  │         │                  │           │
│                  │         ▼                  ▼           │
│                  │  ┌─────────────────────────────────┐  │
│                  │  │         ChromaDB                │  │
│                  │  │   Vector Store (Embeddings)     │  │
│                  │  └─────────────────────────────────┘  │
└──────────────────┴──────────────────────────────────────┘
```

### Tech Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn
- **RAG Framework**: LangChain
- **LLM**: OpenAI GPT-4o (configurable)
- **Embeddings**: OpenAI `text-embedding-3-small`
- **Vector Store**: ChromaDB (local persistence)
- **PDF Parsing**: pdfplumber
- **Web Scraping**: BeautifulSoup4
- **Frontend**: Vanilla HTML/CSS/JS (zero dependencies, deployable anywhere)

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key → [platform.openai.com](https://platform.openai.com)
- (Optional) Docker + Docker Compose

---

### Option A — Run Locally (Python)

```bash
# 1. Clone the repo
git clone https://github.com/your-username/KnowledgeGPT.git
cd KnowledgeGPT

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r backend/requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Run the server
cd backend
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

### Option B — Docker Compose

```bash
# 1. Clone and configure
git clone https://github.com/your-username/KnowledgeGPT.git
cd KnowledgeGPT
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 2. Launch
docker-compose up --build

# 3. Open in browser
open http://localhost:8000
```

---

## 📡 API Reference

The REST API is fully documented at `http://localhost:8000/docs` (Swagger UI).

### Core Endpoints

#### Health Check
```
GET /api/health
```

#### Ingest a PDF
```
POST /api/ingest/pdf
Content-Type: multipart/form-data

file: <PDF file>
```

#### Ingest a URL
```
POST /api/ingest/url
Content-Type: application/json

{
  "url": "https://docs.example.com/policies",
  "custom_title": "Company Policies"   // optional
}
```

#### Ingest Plain Text
```
POST /api/ingest/text
Content-Type: application/json

{
  "content": "...",
  "title": "Document Title",
  "source_label": "manual-entry"
}
```

#### Query the Knowledge Base
```
POST /api/query
Content-Type: application/json

{
  "query": "What is the refund policy for enterprise customers?",
  "conversation_history": []   // optional: prior turns for multi-turn chat
}
```

**Response:**
```json
{
  "query": "What is the refund policy for enterprise customers?",
  "answer": "According to the Enterprise Agreement (Page 4), enterprise customers...",
  "sources": [
    {
      "source": "enterprise-agreement-2024.pdf",
      "source_type": "pdf",
      "title": "enterprise-agreement-2024.pdf",
      "page": 4,
      "relevance_score": 0.87
    }
  ],
  "retrieved_chunks": 5,
  "token_usage": { "prompt_tokens": 1240, "completion_tokens": 180 }
}
```

#### List Documents
```
GET /api/documents
```

#### Delete a Document
```
DELETE /api/documents?source=<filename-or-url>
```

#### Knowledge Base Stats
```
GET /api/stats
```

---

## ⚙️ Configuration

All settings are controlled via `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI API key |
| `MODEL_NAME` | `gpt-4o` | LLM model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Tokens per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector DB storage path |
| `DEBUG` | `false` | Enable debug logging |

---

## 🗂️ Project Structure

```
KnowledgeGPT/
├── backend/
│   ├── main.py            # FastAPI application & routes
│   ├── config.py          # Pydantic settings (env-driven)
│   ├── requirements.txt
│   └── rag/
│       ├── __init__.py
│       ├── ingestion.py   # PDF, URL, text → vector chunks
│       ├── retrieval.py   # Semantic search + doc management
│       └── chain.py       # RAG pipeline + LLM generation
├── frontend/
│   └── index.html         # Single-page app (self-contained)
├── .env.example           # Environment template
├── .gitignore
├── docker-compose.yml
├── Dockerfile
└── README.md
```

---

## 🔌 Extending KnowledgeGPT

### Add SharePoint / Google Drive Support

Implement additional ingestion modules in `backend/rag/ingestion.py`:

```python
def ingest_sharepoint(site_url: str, file_path: str, token: str) -> dict:
    # Use Microsoft Graph API to fetch file content
    ...
```

Add the corresponding endpoint in `main.py` and a toggle button in the frontend sidebar.

### Switch LLM Provider

Swap OpenAI for any LangChain-compatible LLM in `backend/rag/chain.py`:

```python
# Anthropic Claude
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")

# Local Ollama
from langchain_community.llms import Ollama
llm = Ollama(model="llama3.1")
```

### Use a Different Vector Store

ChromaDB can be swapped for Pinecone, Weaviate, or pgvector with minimal changes:

```python
# Pinecone
from langchain_pinecone import PineconeVectorStore
vectorstore = PineconeVectorStore(index_name="knowledge-base", embedding=embeddings)
```

---

## 📊 Use Cases

- **Legal teams** — Query contracts, NDAs, and compliance documents
- **HR & Ops** — SOPs, onboarding docs, policy lookup
- **Engineering** — Internal wikis, architecture docs, runbooks
- **Sales** — Product specs, pricing sheets, competitive intel
- **Customer Support** — Knowledge bases, FAQs, troubleshooting guides

---

## 🛡️ Security Notes

- API keys are loaded from environment variables — never hardcoded
- CORS is configurable — restrict `CORS_ORIGINS` in production
- File size is limited to 50 MB per upload
- Vector data is stored locally — no data leaves your infrastructure (except OpenAI API calls)
- For air-gapped deployments, use Ollama + a local embedding model

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 FAQ

**Q: Can I use this without an OpenAI API key?**
Yes — swap the LLM and embedding model for a local alternative (see "Switch LLM Provider" above).

**Q: Where is the vector data stored?**
Locally in `./chroma_db/`. This directory is gitignored and excluded from Docker build context.

**Q: Can I deploy this to the cloud?**
Yes — it's a standard FastAPI app. Deploy to Railway, Render, Fly.io, AWS ECS, or GCP Cloud Run. Mount a persistent volume for `chroma_db`.

**Q: Does it support tables in PDFs?**
pdfplumber has basic table extraction support. For complex table-heavy PDFs, consider adding `camelot-py` or `tabula-py`.
