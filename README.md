# Chat with PDF: Production RAG Chatbot

A high-performance Retrieval-Augmented Generation (RAG) chatbot web application powered by **Google Gemini** and **FAISS** vector search. Upload documents (PDF, DOCX, TXT, MD, CSV) and interact with an intelligent assistant that grounds answers strictly in your documents, cites source files with exact page numbers, and supports real-time token streaming.

---

## Key Highlights

- **Multi-Format Ingestion**: Supports PDF (page-by-page extraction via `pypdf`), DOCX (`python-docx`), plain text, Markdown, and CSV.
- **Intelligent Chunking**: Employs `RecursiveCharacterTextSplitter` preserving detailed metadata per chunk (`document_id`, `filename`, `page_number`, `chunk_index`, and unique chunk ID).
- **Persistent Vector Store**: Uses **FAISS** with local persistence on disk, avoiding in-memory state loss across server restarts.
- **Query Rewriting & Conversation Memory**: Conversational memory automatically contextualizes follow-up questions into standalone queries before retrieval.
- **Two-Stage Retrieval & Reranking**: Candidate retrieval combined with lexical relevance scoring, deduplication, and top-k selection.
- **Grounded Generation & Page Citations**: Responses cite `[Source: filename, page N]` and provide structured interactive source cards in the UI.
- **Real-Time SSE Streaming**: Token-by-token streaming via Server-Sent Events (`/chat/stream`) or atomic responses (`/chat`).
- **Modern UI & Debug Panel**: Dark-mode glassmorphic interface with document management, multi-file uploads, active document filtering, and an inspectable debug drawer showing retrieval scores and latency breakdown.
- **Built-in Evaluation Suite**: Benchmark retrieval recall, citation rate, refusal accuracy, and latency using `evaluation/evaluate.py`.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[File Upload PDF/DOCX/TXT] --> B[File Validation & SHA-256 Deduplication]
        B --> C[Page-by-Page Text Extraction]
        C --> D[RecursiveCharacter Chunking 800/120]
        D --> E[Gemini Embeddings models/gemini-embedding-001]
        E --> F[FAISS Persistent Vector Store]
    end

    subgraph Chat & Retrieval
        U[User Message] --> H[Conversation Memory]
        H --> I{Follow-up Query?}
        I -- Yes --> J[Query Rewriting via Gemini]
        I -- No --> K[Standalone Query]
        J --> K
        K --> L[FAISS Similarity Search TOP_K]
        L --> M[Lexical Reranking & Deduplication]
        M --> N[Context Injection & System Prompt]
        N --> O[Gemini 2.5 Flash Generation]
        O --> P[SSE Streaming / JSON Response]
        P --> Q[Source Cards + Citations UI]
    end
```

---

## Project Structure

```
Chat-with-pdf/
├── app.py                     # Entrypoint launcher & alias
├── run.py                     # Uvicorn server launcher
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variables configuration template
├── .gitignore                 # Git ignore rules
│
├── app/
│   ├── __init__.py            # App package exports
│   ├── main.py                # FastAPI factory, middleware, route mounting
│   ├── config.py              # Centralized Pydantic settings & env loader
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Pydantic schemas (requests, responses, sources, debug)
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunking.py        # RecursiveCharacterTextSplitter with metadata
│   │   ├── embeddings.py      # Google Generative AI embeddings wrapper with retry
│   │   ├── prompts.py         # Grounded RAG prompts & query rewriting templates
│   │   └── vector_store.py    # FAISS persistent index manager & operations
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── chat.py            # POST /chat, POST /chat/stream
│   │   ├── documents.py       # POST /upload, GET /documents, DELETE /documents/{id}
│   │   └── health.py          # GET /health
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── conversation.py    # In-memory sliding-window conversation history
│   │   ├── generation.py      # Prompt builder, Gemini generation & stream parser
│   │   ├── ingestion.py       # File parsers, deduplication & document registry
│   │   └── retrieval.py       # Query rewriting, vector search & reranking
│   │
│   └── utils/
│       ├── __init__.py
│       ├── files.py           # Filename sanitization, SHA-256 hashing & validation
│       └── logging.py         # Windows-safe structured logger with request IDs
│
├── evaluation/
│   ├── dataset.json           # Evaluation questions (factual, refusal, follow-up)
│   └── evaluate.py            # Automated RAG metrics scoring script
│
├── static/
│   ├── index.html             # Single-page interface layout
│   ├── styles.css             # Glassmorphic CSS design system
│   └── app.js                 # Frontend application & SSE streaming client
│
├── uploads/                   # Uploaded documents directory
└── faiss_db/                  # Persistent FAISS vector database
```

---

## API Reference

### 1. Health & Status
- **`GET /health`**
  - Returns service status, model name, vector DB backend, document count, and indexed chunk count.

### 2. Document Management
- **`POST /upload`**
  - Accepts `multipart/form-data` with `file`.
  - Validates file type, size limit, extracts pages, chunks text, generates embeddings, and saves to FAISS.
- **`GET /documents`**
  - Returns list of indexed documents with metadata (`document_id`, `filename`, `pages`, `chunks`, `size_bytes`, `upload_timestamp`).
- **`DELETE /documents/{document_id}`**
  - Removes document from the registry, deletes its chunks from FAISS, and removes the file from disk.

### 3. Chat & Retrieval
- **`POST /chat`**
  - Non-streaming request/response.
  - Body:
    ```json
    {
      "message": "What are the main findings in the report?",
      "conversation_id": "optional-uuid",
      "document_ids": ["optional-doc-id-filter"],
      "debug": false
    }
    ```
  - Returns:
    ```json
    {
      "success": true,
      "data": {
        "answer": "...",
        "sources": [
          {
            "document_id": "...",
            "filename": "report.pdf",
            "page": 2,
            "chunk_index": 3,
            "snippet": "...",
            "score": 0.85,
            "source_id": "..."
          }
        ],
        "conversation_id": "...",
        "debug_info": null
      }
    }
    ```

- **`POST /chat/stream`**
  - Server-Sent Events (SSE) streaming.
  - Streams chunk events:
    - `data: {"type": "sources", "data": [...]}`
    - `data: {"type": "token", "data": "word"}`
    - `data: {"type": "done", "conversation_id": "..."}`

---

## Getting Started

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.12, Windows 11)
- Google Gemini API key ([Google AI Studio](https://aistudio.google.com/app/apikey))

### 2. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Configuration
Copy `.env.example` to `.env` and set your API key:
```env
GEMINI_API_KEY="your-gemini-api-key-here"
GEMINI_MODEL="gemini-2.5-flash"
EMBEDDING_MODEL="models/gemini-embedding-001"
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=8
FAISS_INDEX_PATH="./faiss_db"
MAX_FILE_SIZE_MB=50
DEBUG=false
```

### 4. Running the Application
Launch the server using `run.py`:
```bash
python run.py
```
Or directly with uvicorn:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

## Evaluation Framework

The project includes an automated evaluation suite to benchmark the RAG pipeline.

1. Ensure the server is running (`python run.py`).
2. Populate or customize `evaluation/dataset.json` with questions matching your domain.
3. Run the evaluation script:
   ```bash
   python evaluation/evaluate.py
   ```
4. Optional LLM judge mode:
   ```bash
   python evaluation/evaluate.py --llm-judge
   ```

The script evaluates:
- **Retrieval Rate**: Percentage of queries for which relevant document chunks were located.
- **Citation Rate**: Percentage of answers containing valid `[Source: filename, page N]` citations.
- **Refusal Rate**: Correctly refusing or identifying absent information when questions cannot be answered from the provided documents.
- **Latency**: End-to-end response time in milliseconds.
- Results are saved to `evaluation/results.json`.

---

