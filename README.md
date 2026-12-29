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
|  - 800-char / 150-overlap chunks |  |  - Last 10 turns from query_logs |
|  - Ollama /api/embed             |  |  - Strict RAG vs General prompts |
|    (nomic-embed-text, 40/batch)  |  |  - perf_counter() latency +      |
|  - Per-user NumPy cosine index:  |  |    token usage telemetry         |
|    storage/user_{id}/            |  |                                  |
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
