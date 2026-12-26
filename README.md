# IndicQA Multilingual Knowledge Management & QA Platform

A modular-monolith SaaS platform built on top of the existing IndicQA Language-Aware Hybrid RAG pipeline (11 Indic languages + English), stored in an isolated copy at `C:\RAG-platform` so the original running app at `C:\RAG` remains untouched.

## Preserved RAG Pipeline & CPU Optimizations
1. **Language Identification**: TF-IDF (`char_wb` 1–4) + `LogisticRegression` (with Unicode script & Latin fallback).
2. **Sparse Retrieval**: Unicode-aware `BM25Okapi` (preserves Indic combining marks, matras, pulli/virama).
3. **Dense Retrieval**: `intfloat/multilingual-e5-base` (`query: ` / `passage: ` prefixes).
4. **Rank Fusion**: Reciprocal Rank Fusion (`k = 60`).
5. **Cross-Encoder Reranking**: `BAAI/bge-reranker-v2-m3` with CPU INT8 dynamic quantization (`BGE_QUANTIZE_INT8=true`, `BGE_TOP_K=15`, `BGE_MAX_LENGTH=512`, `BGE_BATCH_SIZE=4`).
6. **Extractive Reader**: Fine-tuned `XLM-RoBERTa Large` (`reader_large_ft`) with sliding-window scoring and CLS/null logit margin answerability detection (`NO_ANSWER_NULL_DIFF_THRESHOLD=0.0`).

## Architecture
- **Backend** (`backend/`): FastAPI + SQLAlchemy 2.x + Alembic targeting **MySQL 8.0** (`utf8mb4` via PyMySQL; SQLite supported for isolated tests).
  - `core/`: `config.py`, `security.py` (PBKDF2 hashing, HS256 JWT, safe storage names, path-traversal protection, magic-byte validation), `dependencies.py` (RBAC).
  - `database/`: `base.py`, `session.py`.
  - `models/entities.py`: All 23 normalized tables (`users`, `refresh_tokens`, `workspaces`, `workspace_members`, `workspace_invitations`, `knowledge_bases`, `documents`, `document_versions`, `ingestion_jobs`, `passages`, `embedding_indexes`, `query_sessions`, `queries`, `query_knowledge_bases`, `query_answers`, `query_evidence`, `query_stage_timings`, `evaluation_datasets`, `evaluation_questions`, `evaluation_runs`, `evaluation_results`, `audit_logs`, `notifications`).
  - `alembic/`: Initial schema migration (`0001_initial_schema.py`).
  - `rag/`: `engine.py` (single startup model load, semaphore-bounded CPU inference), `service.py` (multi-KB hybrid retrieval + answerability).
  - `ingestion/`: `extractor.py` (PDF via PyMuPDF with page numbers, DOCX via python-docx, TXT), `pipeline.py` (background ingestion & versioned NumPy index builder).
  - `routers/`: `auth.py`, `workspaces.py`, `knowledge_bases.py`, `qa.py`, `platform.py` (intelligence, evaluation, notifications, admin).
  - `services/audit.py`: Audit logging & notifications.
  - `tests/test_platform.py`: Automated end-to-end tests.
- **Frontend** (`frontend/`): React 18 + Vite + React Router.
  - Pages: Landing, Login, Register, Dashboard, Workspaces, Workspace Detail & Members, Knowledge Bases, KB Detail & Upload, Ask Questions (multi-KB + evidence + abstention), Query History, Document Intelligence, Evaluation Centre, Admin Dashboard, Profile & Settings.

## MySQL 8.0 Setup
1. Open **MySQL Workbench** or `mysql` shell and create the UTF-8 mb4 database:
   ```sql
   CREATE DATABASE indicqa_platform CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   ```
2. Copy `backend\.env.example` to `backend\.env` and set your `DATABASE_URL` and a strong `JWT_SECRET_KEY`.
3. Run Alembic migrations from `backend\`:
   ```cmd
   cd C:\RAG-platform\backend
   C:\RAG\backend\venv\Scripts\activate
   set DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/indicqa_platform?charset=utf8mb4
   alembic upgrade head
   ```

## Running on Windows (CMD)

### 1. Start the Backend
*(Point `READER_MODEL_DIR` to the existing checkpoint so it isn't duplicated on disk.)*
```cmd
cd C:\RAG-platform\backend
C:\RAG\backend\venv\Scripts\activate
set READER_MODEL_DIR=C:\RAG\backend\reader_large_ft
set DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/indicqa_platform?charset=utf8mb4
set JWT_SECRET_KEY=replace-with-a-long-random-secret
set BGE_QUANTIZE_INT8=true
set BGE_BATCH_SIZE=4
set BGE_TOP_K=15
set BGE_MAX_LENGTH=512
set TORCH_NUM_THREADS=4
set TORCH_NUM_INTEROP_THREADS=1
set NO_ANSWER_NULL_DIFF_THRESHOLD=0.0
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 2. Start the Frontend
```cmd
cd C:\RAG-platform\frontend
npm run dev
```

### 3. Run Automated Tests
```cmd
cd C:\RAG-platform\backend
C:\RAG\backend\venv\Scripts\python.exe -m pytest tests/test_platform.py -v
```
