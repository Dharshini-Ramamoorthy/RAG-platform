"""
FastAPI entrypoint for the IndicQA Multilingual Knowledge Management & QA Platform.

Preserves backward-compatible `/api/health` and `/api/ask` endpoints while mounting
all versioned `/api/v1/*` platform routes (auth, workspaces, knowledge bases,
document ingestion, QA + history, document intelligence, evaluation, admin).
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core import config
from database.base import Base
from database.session import SessionLocal, engine, get_db
from models.entities import KnowledgeBase
from rag.engine import rag_engine
from rag.service import answer_across_kbs
from routers import auth, knowledge_bases, platform, qa, workspaces

logger = logging.getLogger("indicqa.backend")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")

app = FastAPI(title="IndicQA Knowledge Management Platform", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount versioned platform routers
app.include_router(auth.router)
app.include_router(workspaces.router)
app.include_router(knowledge_bases.router)
app.include_router(qa.router)
app.include_router(platform.router)


def ensure_builtin_indicqa_kb(db: Session) -> Optional[KnowledgeBase]:
    """Ensure the built-in read-only IndicQA corpus is registered as a separate KB."""
    kb = db.query(KnowledgeBase).filter(KnowledgeBase.slug == config.BUILTIN_INDICQA_SLUG).first()
    if kb:
        return kb
    kb = KnowledgeBase(
        workspace_id=None,
        name="IndicQA Corpus (Built-in)",
        slug=config.BUILTIN_INDICQA_SLUG,
        description="Read-only built-in IndicQA dataset covering 11 Indic languages (2,752 passages).",
        tags=["indicqa", "multilingual", "built-in"],
        is_builtin=True,
        is_read_only=True,
    )
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return kb


@app.on_event("startup")
def startup_event():
    if config.DB_AUTO_CREATE_TABLES:
        Base.metadata.create_all(bind=engine)
    rag_engine.load_models()
    try:
        db = SessionLocal()
        try:
            ensure_builtin_indicqa_kb(db)
        finally:
            db.close()
    except Exception as exc:
        logger.warning(
            "Database not reachable during startup (%s). Run MySQL & 'alembic upgrade head' before using platform features.",
            exc,
        )


# ---------------------------------------------------------------------------
# Backward-compatible legacy endpoints (/api/health, /api/ask)
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str
    language: str = "auto"
    custom_context: Optional[str] = None
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank: bool = True
    language_filter: bool = True
    k_read: int = Field(default=2, ge=1, le=5)
    alpha: float = Field(default=3.0, ge=0.0, le=10.0)


@app.get("/api/health")
def health():
    return {
        "status": "ok" if not rag_engine.startup_errors else "degraded",
        "device": rag_engine.device,
        "reader_model": str(config.READER_DIR) if rag_engine.reader is not None else None,
        "corpus_size": len(rag_engine.passages),
        "retrievers_loaded": rag_engine.dense_enc is not None and rag_engine.reranker is not None,
        "bge_mode": rag_engine.bge_mode,
        "bge_quantize_int8": config.BGE_QUANTIZE_INT8,
        "bge_batch_size": config.BGE_BATCH_SIZE,
        "bge_top_k": config.BGE_TOP_K,
        "bge_max_length": config.BGE_MAX_LENGTH,
        "retrieval_top_n": config.RETRIEVAL_TOP_N,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "no_answer_bge_threshold": config.NO_ANSWER_BGE_THRESHOLD,
        "no_answer_reader_threshold": config.NO_ANSWER_READER_THRESHOLD,
        "no_answer_reader_logit_threshold": config.NO_ANSWER_READER_LOGIT_THRESHOLD,
        "no_answer_null_diff_threshold": config.NO_ANSWER_NULL_DIFF_THRESHOLD,
        "errors": rag_engine.startup_errors,
    }


@app.post("/api/ask")
def ask(req: AskRequest, db: Session = Depends(get_db)):
    if rag_engine.reader is None or rag_engine.tok is None:
        raise HTTPException(
            status_code=503,
            detail=f"Reader model not loaded. Expected checkpoint at {config.READER_DIR}.",
        )
    builtin_stub = KnowledgeBase(
        id=0,
        name="IndicQA Corpus (Built-in)",
        slug=config.BUILTIN_INDICQA_SLUG,
        is_builtin=True,
        is_read_only=True,
    )
    return answer_across_kbs(
        db=db,
        question=req.question,
        knowledge_bases=[] if req.custom_context else [builtin_stub],
        language=req.language,
        custom_context=req.custom_context,
        retrieval_mode=req.retrieval_mode,
        rerank=req.rerank,
        language_filter=req.language_filter,
        k_read=req.k_read,
        alpha=req.alpha,
    )


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(FRONTEND_DIST / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST)), name="frontend")
