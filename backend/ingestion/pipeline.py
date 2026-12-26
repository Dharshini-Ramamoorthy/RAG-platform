"""Document ingestion & NumPy embedding index builder for user Knowledge Bases."""

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
from sqlalchemy.orm import Session

from core import config
from core.security import resolve_safe_path
from database.session import SessionLocal
from ingestion.extractor import chunk_pages, extract_pages
from models.entities import (
    Document,
    DocumentVersion,
    EmbeddingIndex,
    IngestionJob,
    Passage,
)
from rag.engine import rag_engine
from services.audit import log_audit, notify_user

logger = logging.getLogger("indicqa.ingestion")


def rebuild_kb_index(db: Session, kb_id: int) -> EmbeddingIndex:
    """Rebuild a versioned NumPy embedding index for all ready passages in a KB."""
    passages: List[Passage] = (
        db.query(Passage)
        .filter(Passage.knowledge_base_id == kb_id)
        .order_by(Passage.id.asc())
        .all()
    )
    prev = (
        db.query(EmbeddingIndex)
        .filter(EmbeddingIndex.knowledge_base_id == kb_id)
        .order_by(EmbeddingIndex.version.desc())
        .first()
    )
    next_version = (prev.version + 1) if prev else 1

    # Deactivate previous active indexes
    db.query(EmbeddingIndex).filter(
        EmbeddingIndex.knowledge_base_id == kb_id,
        EmbeddingIndex.is_active.is_(True),
    ).update({"is_active": False})

    relpath = f"kb_{kb_id}_v{next_version}.npy"
    abs_path = resolve_safe_path(config.INDEX_DIR, relpath)

    if passages:
        texts = [p.text for p in passages]
        if rag_engine.dense_enc is not None:
            emb = rag_engine.encode_texts(texts, prefix="passage: ")
        else:
            # Test-mode fallback when SKIP_MODEL_LOAD=true
            emb = np.zeros((len(texts), 768), dtype=np.float32)
        emb_dim = int(emb.shape[1])
        np.save(abs_path, emb)
        passage_ids = [p.id for p in passages]
        for row_idx, p in enumerate(passages):
            p.embedding_row = row_idx
    else:
        emb_dim = 768
        np.save(abs_path, np.zeros((0, emb_dim), dtype=np.float32))
        passage_ids = []

    idx = EmbeddingIndex(
        knowledge_base_id=kb_id,
        version=next_version,
        model_name="intfloat/multilingual-e5-base",
        embedding_dim=emb_dim,
        passage_count=len(passages),
        index_relpath=relpath,
        passage_ids_json=passage_ids,
        is_active=True,
    )
    db.add(idx)
    db.commit()
    db.refresh(idx)
    rag_engine.invalidate_kb_cache(kb_id)
    return idx


def process_ingestion_job(job_id: int) -> None:
    """Background worker function executed via FastAPI BackgroundTasks (no Celery needed)."""
    db = SessionLocal()
    try:
        job = db.get(IngestionJob, job_id)
        if not job:
            return
        doc = db.get(Document, job.document_id)
        if not doc:
            job.status = "failed"
            job.error_message = "Document record no longer exists."
            db.commit()
            return

        job.status = "running"
        job.stage = "extracting"
        job.progress_pct = 15
        job.started_at = datetime.now(timezone.utc)
        doc.status = "processing"
        doc.error_message = None
        db.commit()

        ver = (
            db.query(DocumentVersion)
            .filter(
                DocumentVersion.document_id == doc.id,
                DocumentVersion.version_number == doc.current_version,
            )
            .first()
        )
        if not ver:
            raise RuntimeError("Document version file metadata missing.")

        abs_file = resolve_safe_path(config.UPLOAD_DIR, ver.storage_relpath)
        if not abs_file.exists():
            raise FileNotFoundError("Stored document file not found on disk.")

        pages = extract_pages(abs_file, doc.file_ext)
        if not pages:
            raise ValueError("No readable text could be extracted from the uploaded file.")

        job.stage = "chunking"
        job.progress_pct = 40
        db.commit()

        chunks = chunk_pages(
            pages,
            target_chars=config.CHUNK_TARGET_CHARS,
            overlap_chars=config.CHUNK_OVERLAP_CHARS,
        )
        if not chunks:
            raise ValueError("Document produced zero text chunks.")

        # Replace previous passages for this document version
        db.query(Passage).filter(Passage.document_id == doc.id).delete()
        db.flush()

        sample_text = " ".join(c["text"][:300] for c in chunks[:3])
        detected_lang = rag_engine.predict_language(sample_text) if sample_text else "en"

        for ch in chunks:
            p_lang = rag_engine.predict_language(ch["text"]) if len(ch["text"]) > 20 else detected_lang
            db.add(
                Passage(
                    knowledge_base_id=doc.knowledge_base_id,
                    document_id=doc.id,
                    version_number=doc.current_version,
                    chunk_index=ch["chunk_index"],
                    page_number=ch["page_number"],
                    language=p_lang,
                    text=ch["text"],
                    char_count=len(ch["text"]),
                )
            )
        doc.page_count = max((p[0] for p in pages if p[0] is not None), default=None)
        doc.detected_language = detected_lang
        doc.passage_count = len(chunks)
        db.commit()

        job.stage = "indexing"
        job.progress_pct = 75
        db.commit()

        rebuild_kb_index(db, doc.knowledge_base_id)

        doc.status = "ready"
        job.status = "completed"
        job.stage = "completed"
        job.progress_pct = 100
        job.completed_at = datetime.now(timezone.utc)
        log_audit(
            db,
            action="document.ingested",
            resource_type="document",
            user_id=doc.uploaded_by_id,
            resource_id=doc.id,
            details={"kb_id": doc.knowledge_base_id, "passages": len(chunks), "lang": detected_lang},
        )
        if doc.uploaded_by_id:
            notify_user(
                db,
                user_id=doc.uploaded_by_id,
                title="Document ready",
                message=f"'{doc.filename}' was indexed ({len(chunks)} passages, detected language: {detected_lang}).",
                level="success",
            )
        db.commit()
    except Exception as exc:
        logger.exception("Ingestion failed for job %s: %s", job_id, exc)
        db.rollback()
        job = db.get(IngestionJob, job_id)
        if job:
            job.status = "failed"
            job.stage = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            doc = db.get(Document, job.document_id)
            if doc:
                doc.status = "failed"
                doc.error_message = str(exc)
                if doc.uploaded_by_id:
                    notify_user(
                        db,
                        user_id=doc.uploaded_by_id,
                        title="Document processing failed",
                        message=f"'{doc.filename}' failed to process: {exc}",
                        level="error",
                    )
            db.commit()
    finally:
        db.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
