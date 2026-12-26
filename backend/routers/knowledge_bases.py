"""Knowledge base management and secure document upload/download/reprocessing."""

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core import config
from core.dependencies import get_current_user, require_kb_access, require_workspace_role
from core.security import resolve_safe_path, safe_storage_name, validate_file_magic
from database.session import get_db
from ingestion.pipeline import process_ingestion_job, rebuild_kb_index, sha256_file
from models.entities import (
    Document,
    DocumentVersion,
    IngestionJob,
    KnowledgeBase,
    User,
    Workspace,
    WorkspaceMember,
)
from rag.engine import rag_engine
from services.audit import log_audit

router = APIRouter(prefix="/api/v1/knowledge-bases", tags=["knowledge-bases"])


class KBCreate(BaseModel):
    workspace_id: int
    name: str = Field(min_length=1, max_length=180)
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class KBUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=180)
    description: Optional[str] = None
    tags: Optional[List[str]] = None


def _kb_dict(kb: KnowledgeBase, doc_count: Optional[int] = None) -> dict:
    return {
        "id": kb.id,
        "workspace_id": kb.workspace_id,
        "name": kb.name,
        "slug": kb.slug,
        "description": kb.description,
        "tags": kb.tags or [],
        "is_builtin": kb.is_builtin,
        "is_read_only": kb.is_read_only,
        "document_count": doc_count if doc_count is not None else len(kb.documents),
        "passage_count": len(rag_engine.passages) if kb.is_builtin else None,
        "created_at": kb.created_at.isoformat() if kb.created_at else None,
    }


def _doc_dict(d: Document) -> dict:
    return {
        "id": d.id,
        "knowledge_base_id": d.knowledge_base_id,
        "filename": d.filename,
        "file_ext": d.file_ext,
        "file_size_bytes": d.file_size_bytes,
        "detected_language": d.detected_language,
        "page_count": d.page_count,
        "passage_count": d.passage_count,
        "status": d.status,
        "error_message": d.error_message,
        "current_version": d.current_version,
        "created_at": d.created_at.isoformat() if d.created_at else None,
        "updated_at": d.updated_at.isoformat() if d.updated_at else None,
    }


@router.get("")
def list_knowledge_bases(
    workspace_id: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    q = db.query(KnowledgeBase)
    if workspace_id is not None:
        require_workspace_role(db, workspace_id, user, min_role="viewer")
        q = q.filter((KnowledgeBase.workspace_id == workspace_id) | (KnowledgeBase.is_builtin.is_(True)))
    else:
        owned_ws_ids = [
            w.id for w in db.query(Workspace.id).filter(Workspace.owner_id == user.id).all()
        ]
        member_ws_ids = [
            m.workspace_id
            for m in db.query(WorkspaceMember.workspace_id).filter(WorkspaceMember.user_id == user.id).all()
        ]
        ws_ids = list(set(owned_ws_ids + member_ws_ids))
        q = q.filter(
            (KnowledgeBase.is_builtin.is_(True))
            | (KnowledgeBase.workspace_id.in_(ws_ids or [-1]))
        )
    kbs = q.order_by(KnowledgeBase.is_builtin.desc(), KnowledgeBase.id.asc()).all()
    return [_kb_dict(kb) for kb in kbs]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_kb(
    req: KBCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    require_workspace_role(db, req.workspace_id, user, min_role="editor")
    kb = KnowledgeBase(
        workspace_id=req.workspace_id,
        name=req.name.strip(),
        description=req.description,
        tags=[t.strip() for t in req.tags if t.strip()],
        created_by_id=user.id,
    )
    db.add(kb)
    db.flush()
    log_audit(db, action="kb.create", resource_type="knowledge_base", user_id=user.id, workspace_id=req.workspace_id, resource_id=kb.id)
    db.commit()
    db.refresh(kb)
    return _kb_dict(kb, 0)


@router.get("/{kb_id}")
def get_kb(kb_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    kb = require_kb_access(db, kb_id, user, min_role="viewer")
    docs = (
        db.query(Document)
        .filter(Document.knowledge_base_id == kb.id)
        .order_by(Document.id.desc())
        .all()
    )
    data = _kb_dict(kb, len(docs))
    data["documents"] = [_doc_dict(d) for d in docs]
    return data


@router.patch("/{kb_id}")
def update_kb(
    kb_id: int,
    req: KBUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    kb = require_kb_access(db, kb_id, user, min_role="editor", write=True)
    if req.name is not None:
        kb.name = req.name.strip()
    if req.description is not None:
        kb.description = req.description
    if req.tags is not None:
        kb.tags = [t.strip() for t in req.tags if t.strip()]
    log_audit(db, action="kb.update", resource_type="knowledge_base", user_id=user.id, workspace_id=kb.workspace_id, resource_id=kb.id)
    db.commit()
    db.refresh(kb)
    return _kb_dict(kb)


@router.delete("/{kb_id}")
def delete_kb(kb_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    kb = require_kb_access(db, kb_id, user, min_role="owner", write=True)
    rag_engine.invalidate_kb_cache(kb.id)
    log_audit(db, action="kb.delete", resource_type="knowledge_base", user_id=user.id, workspace_id=kb.workspace_id, resource_id=kb.id, details={"name": kb.name})
    db.delete(kb)
    db.commit()
    return {"status": "deleted", "knowledge_base_id": kb_id}


@router.post("/{kb_id}/documents", status_code=status.HTTP_202_ACCEPTED)
async def upload_documents(
    kb_id: int,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    kb = require_kb_access(db, kb_id, user, min_role="editor", write=True)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results = []
    for upload in files:
        display_name, gen_name = safe_storage_name(upload.filename or "document.txt")
        ext = Path(display_name).suffix.lower()
        if ext not in config.ALLOWED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT.",
            )

        content = await upload.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail=f"File '{display_name}' is empty.")
        if len(content) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{display_name}' exceeds the {config.MAX_UPLOAD_MB} MB limit.",
            )
        if not validate_file_magic(ext, content[:1024]):
            raise HTTPException(
                status_code=400,
                detail=f"File '{display_name}' content does not match its '{ext}' extension.",
            )

        rel_path = f"kb_{kb.id}/{gen_name}"
        abs_path = resolve_safe_path(config.UPLOAD_DIR, rel_path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(content)
        digest = sha256_file(abs_path)

        doc = Document(
            knowledge_base_id=kb.id,
            filename=display_name,
            file_ext=ext,
            file_size_bytes=len(content),
            content_sha256=digest,
            status="pending",
            current_version=1,
            uploaded_by_id=user.id,
        )
        db.add(doc)
        db.flush()

        db.add(
            DocumentVersion(
                document_id=doc.id,
                version_number=1,
                storage_relpath=rel_path,
                file_size_bytes=len(content),
                content_sha256=digest,
                uploaded_by_id=user.id,
            )
        )
        job = IngestionJob(
            document_id=doc.id,
            knowledge_base_id=kb.id,
            status="queued",
            stage="queued",
            progress_pct=0,
        )
        db.add(job)
        db.flush()
        log_audit(
            db,
            action="document.upload",
            resource_type="document",
            user_id=user.id,
            workspace_id=kb.workspace_id,
            resource_id=doc.id,
            details={"filename": display_name, "size": len(content)},
        )
        db.commit()
        db.refresh(doc)
        background_tasks.add_task(process_ingestion_job, job.id)
        item = _doc_dict(doc)
        item["job_id"] = job.id
        results.append(item)

    return {"uploaded": results}


@router.get("/{kb_id}/documents/{doc_id}/download")
def download_document(
    kb_id: int,
    doc_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    require_kb_access(db, kb_id, user, min_role="viewer")
    doc = db.query(Document).filter(Document.id == doc_id, Document.knowledge_base_id == kb_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    ver = (
        db.query(DocumentVersion)
        .filter(DocumentVersion.document_id == doc.id, DocumentVersion.version_number == doc.current_version)
        .first()
    )
    if not ver:
        raise HTTPException(status_code=404, detail="Document file version not found.")
    abs_path = resolve_safe_path(config.UPLOAD_DIR, ver.storage_relpath)
    if not abs_path.exists():
        raise HTTPException(status_code=404, detail="Stored file not found.")
    return FileResponse(path=str(abs_path), filename=doc.filename)


@router.post("/{kb_id}/documents/{doc_id}/reprocess", status_code=status.HTTP_202_ACCEPTED)
def reprocess_document(
    kb_id: int,
    doc_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    kb = require_kb_access(db, kb_id, user, min_role="editor", write=True)
    doc = db.query(Document).filter(Document.id == doc_id, Document.knowledge_base_id == kb_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    job = IngestionJob(
        document_id=doc.id,
        knowledge_base_id=kb.id,
        status="queued",
        stage="queued",
        progress_pct=0,
    )
    doc.status = "pending"
    doc.error_message = None
    db.add(job)
    log_audit(db, action="document.reprocess", resource_type="document", user_id=user.id, workspace_id=kb.workspace_id, resource_id=doc.id)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(process_ingestion_job, job.id)
    return {"status": "queued", "job_id": job.id, "document_id": doc.id}


@router.delete("/{kb_id}/documents/{doc_id}")
def delete_document(
    kb_id: int,
    doc_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    kb = require_kb_access(db, kb_id, user, min_role="editor", write=True)
    doc = db.query(Document).filter(Document.id == doc_id, Document.knowledge_base_id == kb_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    for ver in doc.versions:
        try:
            abs_p = resolve_safe_path(config.UPLOAD_DIR, ver.storage_relpath)
            if abs_p.exists():
                abs_p.unlink()
        except Exception:
            pass
    log_audit(db, action="document.delete", resource_type="document", user_id=user.id, workspace_id=kb.workspace_id, resource_id=doc.id, details={"filename": doc.filename})
    db.delete(doc)
    db.commit()
    rebuild_kb_index(db, kb.id)
    return {"status": "deleted", "document_id": doc_id}
