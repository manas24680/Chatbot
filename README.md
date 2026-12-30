# Chatbot (Local Ollama Edition)

A production-structured, 100% free, **fully local 5-layer RAG Chatbot** using React + Vite, FastAPI + PyJWT/bcrypt, pypdf + NumPy cosine vector search, **Ollama** (local LLM + local embeddings — no API keys required), and SQLAlchemy 2.x (SQLite default, 1-line switch to MySQL).

---

## Screenshots

| Sign In | Home Screen |
| :---: | :---: |
| ![Sign In](screenshots/login.png) | ![Home Screen](screenshots/home.png) |

| Chat & RAG | Analytics & Logs |
| :---: | :---: |
| ![Chat and RAG](screenshots/chat.png) | ![Analytics and Logs](screenshots/logs.png) |

---

## Key Features

- **Guest Mode & Auth**: Try the chatbot immediately without signing in (zero DB persistence, up to 2 temporary RAM-only PDF/TXT files before prompting sign-in), or create an account with **email or mobile login**, JWT auth, editable profile (first/last name, username, DOB auto-slash + calendar, country-code phone rules, city autocomplete, private avatar), and safe account deletion.
- **Fast Local Streaming (Ollama)**: Live SSE word-by-word streaming via `llama3.2` with a slim inline cursor, **Stop generating**, **Message queueing** (keep typing & press Enter while a reply is still streaming), `keep_alive: 30m`, and compact history trimming so greetings stay sub-second on CPU.
- **Smart On-Demand RAG**: Upload PDF/TXT via `+`, Sidebar, or **Drag & Drop**. Attachments are **one-shot per prompt** (auto-clear from above the chat bar after sending) and saved in the **Knowledge Base** sidebar for one-click re-attaching or deletion. Local embeddings (`nomic-embed-text`) only run when needed.
- **Profile Grounding & Privacy**: On-demand grounding against saved user profile facts (plainly replies *"I don't have that info yet."* for unknown details), live device date/time injection when asked, and lightweight regex **PII masking** for emails & 10-digit phone numbers in replies and logs.
- **Modern Chat UX**: Clean WhatsApp-style monochrome UI, icon-only **Copy** (with toast), **Copy code** buttons on code blocks, **Regenerate**, **Edit & resend**, **Thumbs Up / Down** (green / red + feedback note on thumbs down), **Voice input** (Web Speech API), **Scroll-to-bottom** arrow, free scrolling during streaming, clickable new-tab links, **Google Translate**, **Export `.md`**, **Conversation search & rename**, dynamic starter prompts, and **confirm-delete dialogs** for chats & documents.
- **Analytics & Logs**: Dedicated dashboard tracking query modes (`General | RAG`), latency breakdowns (`retrieval_ms`, `llm_ms`, `total_latency_ms`), token usage, and user feedback.

---

## Architecture Diagram

```text
+------------------------------------------------------------------------+
|  Layer 1: Frontend (React + Vite, :5173)                               |
|  AuthForm | ProfileModal | Sidebar | ChatWindow (+ upload) | Analytics |
|  src/api/client.js  -->  JWT Bearer Header + 401 Auto-Logout           |
+-----------------------------------+------------------------------------+
                                    | HTTP / JSON / Multipart
                                    v
+------------------------------------------------------------------------+
|  Layer 2: Free API & Auth Layer (FastAPI, :8000)                       |
|  PyJWT (HS256) + bcrypt | Sliding-Window Rate Limiter (20 req/min/user)|
|  Routers: auth & profile | documents | chat & sessions | feedback |    |
|           analytics                                                    |
+------------------+----------------------------------+------------------+
                   |                                  |
                   v                                  v
+----------------------------------+  +----------------------------------+
|  Layer 3: RAG & Knowledge Base   |  |  Layer 4: LLM & Prompt Layer     |
|  - pypdf ([Page N]) / UTF-8 TXT  |  |  - Local Ollama (/api/chat)      |
|  - 800-char / 150-overlap chunks |  |  - Last 4 trimmed turns + SSE    |
|  - Ollama /api/embed             |  |  - Strict RAG vs General prompts |
|    (nomic-embed-text, 40/batch)  |  |  - On-demand profile & clock ctx |
|  - Per-user NumPy cosine index:  |  |  - Regex PII masking + latency   |
|    storage/user_{id}/            |  |    & token usage telemetry       |
|      chunks.json + vectors.npy   |  |                                  |
+------------------+---------------+  +-----------------+----------------+
                   |                                    |
                   +-----------------+------------------+
                                     v
+------------------------------------------------------------------------+
|  Layer 5: SQL Database Layer (SQLAlchemy 2.x)                          |
|  SQLite default (PRAGMA foreign_keys=ON) | MySQL-ready via pymysql     |
|  Tables: users | documents | chat_sessions | query_logs |              |
|          user_feedback | latency_logs                                  |
+------------------------------------------------------------------------+
```

---

## Quick Setup

### 1. Install Ollama & Pull Models (Free, Local, No API Key)

**Windows PowerShell:**
```powershell
winget install Ollama.Ollama
# Restart terminal if needed, then pull both models:
ollama pull llama3.2
ollama pull nomic-embed-text
```

*(Ollama runs automatically at `http://127.0.0.1:11434`. If it isn't running, start it with `ollama serve`.)*

### 2. Backend (FastAPI)

**Windows PowerShell:**
```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

### 3. Frontend (React + Vite)

**Windows PowerShell** (uses `npm.cmd` if `npm.ps1` is blocked by execution policy):
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173`.

---

## Switching from SQLite to MySQL (1-Line Change)

`pymysql` is included in `backend/requirements.txt`, and all models use explicit `String(length)` and `Text` columns.

1. Create a database in MySQL:
   ```sql
   CREATE DATABASE ai_rag_chatbot CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```
2. Update **one line** in `backend/.env`:
   ```env
   DATABASE_URL=mysql+pymysql://DB_USER:DB_PASSWORD@localhost:3306/ai_rag_chatbot
   ```
3. Restart `uvicorn app.main:app --reload --port 8000`. All 6 tables are automatically created on startup.
