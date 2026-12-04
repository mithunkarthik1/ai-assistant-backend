# AI Assistant Backend (RAG + Document Intelligence)

FastAPI backend for an enterprise Retrieval-Augmented Generation (RAG) assistant powered by **LangChain**, **FastEmbed**, **Qdrant Cloud**, and **PostgreSQL**. It handles multi-format document ingestion with OCR, incremental hash-based chunk indexing, dual-store vector/relational synchronization, smart multi-document retrieval, and JWT-authenticated chat.

---

## Architecture & Full RAG Flow

### 1. End-to-End Request & Retrieval Flow

```text
Client / Frontend
   │
   ▼
POST /api/v1/assistant/chat  (JWT Auth)
   │
   ▼
src/assistant/service.py  (Unified Orchestrator)
   ├── Greeting / General Q&A ──▶ Direct LLM response (no false citations)
   ├── Project Inquiry        ──▶ Agentic workflow (LangGraph + Project API)
   └── Policy / Document RAG  ──▶ src/rag/service.py
         │
         ├─ 1. Target Detection      (filename, keyword & initialism matching, e.g. "mitrah soft" -> "ms")
         ├─ 2. Query Contextualizer  (resolves follow-ups & prior clarification replies like "both")
         ├─ 3. Vector Search         (FastEmbed BAAI/bge-small-en-v1.5 -> Qdrant Cloud COSINE search)
         ├─ 4. Authoritative Fetch   (hydrates chunk text from PostgreSQL + auto-prunes orphan Qdrant points)
         ├─ 5. Hybrid Lexical Boost  (PostgreSQL ILIKE phrase/keyword match & spurious-chunk filtering)
         ├─ 6. Disambiguation        (narrows competing docs by chunk content, or prompts user to pick)
         └─ 7. Grounded Synthesis    (LangChain LCEL prompt -> cited answer + calculation breakdown + media tags)
```

### 2. Document Ingestion & Incremental Indexing Flow

```text
Upload (.pdf, .docx, .md, .txt) ──▶ POST /api/v1/documents/upload
   │
   ├─ 1. Extraction & OCR (src/utils/ocr_helper.py)
   │     ├─ PDF: PyMuPDF primary + pypdf fallback; OCR on embedded images & 200-DPI scan fallback (< 40 chars)
   │     ├─ DOCX: Paragraphs, headings, tables & embedded images saved to backend/data/media/<doc_id>/ + OCR
   │     └─ MD / TXT: Logical page & section segmentation
   │
   ├─ 2. Document Hash Check (SHA-256)
   │     └─ If file_hash & chunks already match PostgreSQL ──▶ 0 embeddings computed (all chunks skipped)
   │
   ├─ 3. Hybrid Structure-Aware Chunking
   │     ├─ Tracks section/topic headings, bullet clauses, code fences & tables
   │     ├─ Generates deterministic chunk IDs: doc_<short_id>_<section>_<topic>_<idx>
   │     └─ Computes normalized chunk SHA-256 (content_hash) to ignore trivial whitespace diffs
   │
   └─ 4. Incremental Diff & Dual-Store Sync
         ├─ Unchanged chunk_id + content_hash ──▶ SKIP (0 embedding calls)
         ├─ Modified or new chunks            ──▶ FastEmbed (384-dim) ──▶ Upsert Qdrant + PostgreSQL
         └─ Removed chunk_ids                 ──▶ Delete from Qdrant + PostgreSQL
```

---

## How Data & Vectors Are Maintained

The backend uses a **dual-store architecture** where **PostgreSQL is the source of truth** and **Qdrant Cloud is the dedicated vector index**:

| Store | What It Maintains | Key Details |
| :--- | :--- | :--- |
| **PostgreSQL** (`src/rag/model.py`) | `documents` | Document registry: `document_id`, `file_name`, `file_hash`, `file_type`, `status` (`PROCESSING`, `INDEXED`, `UPDATED`, `FAILED`), `chunk_count`, timestamps |
| | `document_chunks` | Authoritative chunk text, `chunk_id`, `section`, `topic`, `chunk_index`, `page_number`, `content_hash` |
| | `chat_sessions`, `chat_messages` | Persistent conversation sessions and user/assistant message history |
| **PostgreSQL** (`src/auth/model.py`) | `users`, `refresh_tokens`, `access_token_blacklist` | User accounts (Argon2 password hashing), refresh tokens, and revoked JWT tracking |
| **Qdrant Cloud** (`src/database/qdrant.py`) | Collection `document_chunks` | 384-dim `COSINE` vectors keyed by deterministic UUIDv5 IDs (`chunk_id_to_qdrant_id`) with keyword payload indexes (`document_id`, `file_name`, `filename`) and chunk metadata payloads |
| **Local Disk** (`backend/data/`) | Policy PDF & extracted media | `WorkPilot_Company_Policy.pdf` (auto-generated from `POLICY_PAGES` if missing on startup) and extracted DOCX diagram/image assets in `data/media/<document_id>/` |

### Synchronization & Data Integrity Guarantees
- **Startup Bootstrapping:** `docker-entrypoint.sh` runs `alembic upgrade head`, `init_db()` ensures schema readiness, Qdrant collection (`384`-dim `COSINE`) is verified/created, and `index_company_policy()` indexes the default policy handbook (generating the PDF via ReportLab if absent).
- **Empty Qdrant Auto-Recovery:** If PostgreSQL already holds chunks for the default policy while Qdrant `points_count == 0`, startup automatically re-embeds and syncs PostgreSQL chunks into Qdrant.
- **Orphan Pruning:** During search, any Qdrant point whose `chunk_id` no longer exists in PostgreSQL `document_chunks` is automatically deleted from Qdrant.
- **Protected Default Policy:** The system policy (`POLICY_FILE_PATH`) cannot be deleted via the document delete API.

---

## Key RAG Features

- **Multi-Format + OCR Intelligence:** Extracts native text, tables, embedded diagrams/screenshots, and scanned PDF pages via PyMuPDF, `python-docx`, and PyTesseract.
- **Incremental Embeddings (FastEmbed):** Runs `BAAI/bge-small-en-v1.5` locally on CPU (ONNX, 384-dim) and embeds only added or modified chunks.
- **Hybrid Retrieval:** Combines Qdrant semantic similarity search with PostgreSQL `ILIKE` lexical phrase/keyword boosting and low-overlap noise filtering.
- **Smart Document Targeting & Disambiguation:** Automatically scopes queries matching a filename, keyword, or initialism (e.g., `"mitrah soft"` → `ms-leave-policy.pdf`), narrows competing documents via chunk-content matches, and prompts for clarification only when multiple documents genuinely tie.
- **Grounded Citations & Visual Media:** Returns page-level source citations, step-by-step calculation breakdowns, and verbatim markdown image links served from `/api/v1/documents/{document_id}/media/{image_name}`.

---

## Source Structure

```text
backend/
├── alembic/                         # Database migration scripts
├── alembic.ini                      # Alembic configuration
├── docker-entrypoint.sh             # Runs Alembic migrations before starting Uvicorn
├── docker-compose.yml               # Backend (8001) and mock Project API (9000) services
├── data/                            # Default policy PDF & extracted DOCX media (gitignored)
└── src/
    ├── main.py                      # FastAPI app, lifespan (DB/Qdrant/policy init), /health
    ├── core/config.py               # Pydantic settings loaded from .env
    ├── database/
    │   ├── connection.py            # Async SQLAlchemy engine, session factory, init_db
    │   └── qdrant.py                # QdrantService wrapper (collection, upsert, search, delete, health)
    ├── rag/
    │   ├── api.py                   # Chat history, policy viewer, document upload/CRUD/media routes
    │   ├── model.py                 # Document, DocumentChunk, ChatSession, ChatMessage ORM models
    │   ├── schema.py                # RAG & document Pydantic schemas
    │   ├── prompts.py               # Grounded RAG and general fallback system prompts
    │   ├── indexer.py               # Incremental diff indexing, Qdrant upserts/deletes & policy sync
    │   ├── retriever.py             # Hybrid vector + lexical retrieval, targeting & disambiguation
    │   └── service.py               # RAG service facade, document CRUD, LCEL synthesis & ChatService
    ├── assistant/
    │   ├── api.py                   # Unified POST /api/v1/assistant/chat endpoint
    │   ├── router.py                # Intent classification (policy vs project vs general)
    │   ├── service.py               # Central orchestrator across RAG and agent workflows
    │   └── schema.py                # Unified request/response schemas
    ├── auth/                        # JWT signin, login, refresh, logout, profile & role dependencies
    ├── utils/
    │   ├── extractor_helper.py      # PDF, DOCX, Markdown & TXT extraction helpers
    │   ├── chunker_helper.py        # Hybrid structure-aware chunking & SHA-256 content hashing
    │   ├── query_helper.py          # Follow-up contextualization, disambiguation & prompt formatting
    │   ├── llm_helper.py            # FastEmbed singleton & OpenAI-compatible LLM factory
    │   ├── ocr_helper.py            # PyTesseract / Pillow image & scanned-page OCR utilities
    │   ├── policy_pdf.py            # Default WorkPilot policy structure & ReportLab PDF generator
    │   └── helper.py                # Password hashing, JWT creation/decoding, input validators
    ├── agents/                      # LangGraph agentic workflow for project queries
    └── project_api_mock/            # Minimal dev-only mock Project API (port 9000)
```

---

## API Endpoints

| Group | Method & Path | Purpose |
| :--- | :--- | :--- |
| **System** | `GET /health`, `GET /api/v1/health` | Verify PostgreSQL, Qdrant Cloud, and embedding model health |
| **Assistant** | `POST /api/v1/assistant/chat` | Main unified chat endpoint (RAG policy Q&A, follow-ups, agent routing) |
| **Chat** | `GET /api/v1/chat/history` | Retrieve conversation history by `session_id` / `document_id` |
| | `GET /api/v1/chat/pdf` | Stream the default policy handbook PDF inline |
| | `GET /api/v1/chat/policy-pages` | Structured JSON pages for the policy handbook viewer |
| **Documents** | `POST /api/v1/documents/upload` | Upload PDF, DOCX, MD, or TXT for incremental indexing |
| | `GET /api/v1/documents` | List registered documents with status and chunk counts |
| | `GET /api/v1/documents/{document_id}` | Inspect document metadata and indexed chunks |
| | `GET /api/v1/documents/{document_id}/pages` | Structured document pages for the handbook viewer |
| | `GET /api/v1/documents/{document_id}/media/{image_name}` | Serve extracted DOCX diagram/image assets |
| | `DELETE /api/v1/documents/{document_id}` | Delete a document from PostgreSQL and purge its Qdrant vectors |
| **Auth** | `POST /api/v1/auth/signin`, `login`, `refresh`, `logout` | JWT account registration, login, token refresh, and revocation |
| | `GET /api/v1/auth/profile` | Retrieve authenticated user profile |

*Note: A minimal development-only mock Project API (`src/project_api_mock/main.py` on port `9000`) is included solely to stub project status/owner/milestone lookups for agentic routing; replace `PROJECT_API_BASE_URL` with your real service in production.*

---

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Key RAG & storage settings in `.env`:

```env
BACKEND_HOST=0.0.0.0
BACKEND_PORT=8001
PROJECT_API_HOST=0.0.0.0
PROJECT_API_PORT=9000

DATABASE_URL=postgresql+psycopg://postgres:your_password@host.docker.internal:5432/chatbot_db
QDRANT_URL=https://your-cluster-id.eu-central-1-0.aws.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION=document_chunks

POLICY_FILE_PATH=data/WorkPilot_Company_Policy.pdf

CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=6
MIN_SIMILARITY=0.60

EMBEDDING_PROVIDER=fastembed
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSION=384

LLM_API_KEY=your_llm_api_key
LLM_MODEL=gemini-3.5-flash-lite
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta
LLM_TEMPERATURE=0.6
```

---

## Run & Test

Start with Docker Compose from `backend/`:

```powershell
docker compose up -d --build
```

Services:
- **Backend API:** `http://localhost:8001` (Swagger docs at `http://localhost:8001/docs`)
- **Mock Project API:** `http://localhost:9000`

Verify health & run tests:

```powershell
Invoke-RestMethod http://localhost:8001/health
.\.venv\Scripts\pytest.exe tests/test_assistant.py -q
```

---

## Sample `curl` Requests

### 1. Login (Get JWT Access Token)

```bash
curl -X POST http://localhost:8001/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "email_address": "user@example.com",
    "password": "YourPassword@123"
  }'
```

*(Copy `data.access_token` from the response into `<ACCESS_TOKEN>` below; register first via `POST /api/v1/auth/signin` if needed.)*

### 2. Ask a RAG Policy Question

```bash
curl -X POST http://localhost:8001/api/v1/assistant/chat \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is the PTO carry-forward limit and remote work stipend?",
    "session_id": "demo-session-1"
  }'
```

### 3. Upload a Document for Incremental Indexing

```bash
curl -X POST http://localhost:8001/api/v1/documents/upload \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -F "file=@data/WorkPilot_Company_Policy.pdf"
```
