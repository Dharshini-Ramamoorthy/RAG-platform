"""Versioned QA & Query History endpoints preserving full RAG pipeline behavior."""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core import config
from core.dependencies import get_current_user, require_kb_access
from database.session import get_db
from models.entities import (
    KnowledgeBase,
    QueryAnswer,
    QueryEvidence,
    QueryKnowledgeBase,
    QueryRecord,
    QuerySession,
    QueryStageTiming,
    User,
)
from rag.service import answer_across_kbs

router = APIRouter(prefix="/api/v1", tags=["qa"])


class PlatformAskRequest(BaseModel):
    question: str = Field(min_length=1)
    language: str = "auto"
    knowledge_base_ids: List[int] = Field(default_factory=list)
    document_id: Optional[int] = None
    session_id: Optional[int] = None
    custom_context: Optional[str] = None
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank: bool = True
    language_filter: bool = True
    k_read: int = Field(default=2, ge=1, le=5)
    alpha: float = Field(default=3.0, ge=0.0, le=10.0)


@router.post("/qa/ask")
def platform_ask(
    req: PlatformAskRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    selected_kbs: List[KnowledgeBase] = []
    if req.custom_context:
        selected_kbs = []
    elif req.knowledge_base_ids:
        for kb_id in req.knowledge_base_ids:
            kb = require_kb_access(db, kb_id, user, min_role="viewer")
            selected_kbs.append(kb)
    else:
        builtin = (
            db.query(KnowledgeBase)
            .filter(KnowledgeBase.slug == config.BUILTIN_INDICQA_SLUG)
            .first()
        )
        if builtin:
            selected_kbs.append(builtin)

    result = answer_across_kbs(
        db=db,
        question=req.question,
        knowledge_bases=selected_kbs,
        language=req.language,
        custom_context=req.custom_context,
        retrieval_mode=req.retrieval_mode,
        rerank=req.rerank,
        language_filter=req.language_filter,
        k_read=req.k_read,
        alpha=req.alpha,
        document_id_filter=req.document_id,
    )

    ws_id = next((kb.workspace_id for kb in selected_kbs if kb.workspace_id is not None), None)
    session_id = req.session_id
    if session_id is None:
        qs = QuerySession(user_id=user.id, workspace_id=ws_id, title=req.question[:120])
        db.add(qs)
        db.flush()
        session_id = qs.id

    rec = QueryRecord(
        session_id=session_id,
        user_id=user.id,
        workspace_id=ws_id,
        question=req.question,
        requested_language=req.language,
        predicted_language=result["predicted_language"],
        retrieval_mode=req.retrieval_mode,
        rerank_enabled=req.rerank,
        language_filter=req.language_filter,
    )
    db.add(rec)
    db.flush()

    for kb in selected_kbs:
        db.add(QueryKnowledgeBase(query_id=rec.id, knowledge_base_id=kb.id))

    rc = result["retrieval_config"]
    db.add(
        QueryAnswer(
            query_id=rec.id,
            answer_text=result["answer"],
            reader_score=result["reader_score"],
            final_score=result["final_score"],
            selected_rank=result["selected_rank"],
            low_confidence=result["low_confidence"],
            abstain_reason=rc.get("abstain_reason"),
            evidence_warning=result["evidence_warning"],
            span_logit=rc.get("span_logit"),
            null_diff=rc.get("null_diff"),
            top_bge_score=rc.get("top_bge_score"),
        )
    )
    for p in result["passages"]:
        db.add(
            QueryEvidence(
                query_id=rec.id,
                rank=p["rank"],
                knowledge_base_id=p.get("knowledge_base_id"),
                document_id=p.get("document_id"),
                document_name=p.get("document_name"),
                passage_ref=str(p.get("passage_id", "")),
                page_number=p.get("page_number"),
                text=p["text"],
                answer_span=p.get("answer_span", ""),
                bge_score=p.get("bge_score"),
                reader_score=p.get("reader_score"),
                final_score=p.get("final_score", 0.0),
                selected=bool(p.get("selected", False)),
            )
        )
    tm = result["stage_timings_ms"]
    db.add(
        QueryStageTiming(
            query_id=rec.id,
            language_detection_ms=tm["language_detection_ms"],
            bm25_retrieval_ms=tm["bm25_retrieval_ms"],
            dense_retrieval_ms=tm["dense_retrieval_ms"],
            rrf_fusion_ms=tm["rrf_fusion_ms"],
            bge_reranking_ms=tm["bge_reranking_ms"],
            xlmr_reader_ms=tm["xlmr_reader_ms"],
            total_ms=tm["total_ms"],
        )
    )
    db.commit()

    result["query_id"] = rec.id
    result["session_id"] = session_id
    return result


@router.get("/history")
def list_history(
    search: Optional[str] = None,
    knowledge_base_id: Optional[int] = None,
    date_from: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    q = db.query(QueryRecord).filter(QueryRecord.user_id == user.id)
    if search:
        q = q.filter(QueryRecord.question.ilike(f"%{search.strip()}%"))
    if knowledge_base_id is not None:
        q = q.join(QueryKnowledgeBase, QueryKnowledgeBase.query_id == QueryRecord.id).filter(
            QueryKnowledgeBase.knowledge_base_id == knowledge_base_id
        )
    if date_from:
        try:
            dt = datetime.fromisoformat(date_from)
            q = q.filter(QueryRecord.created_at >= dt)
        except ValueError:
            pass
    records = q.order_by(QueryRecord.created_at.desc()).limit(limit).all()
    items = []
    for r in records:
        ans = r.answer
        items.append(
            {
                "id": r.id,
                "session_id": r.session_id,
                "question": r.question,
                "predicted_language": r.predicted_language,
                "retrieval_mode": r.retrieval_mode,
                "answer": ans.answer_text if ans else "",
                "low_confidence": ans.low_confidence if ans else False,
                "abstain_reason": ans.abstain_reason if ans else None,
                "evidence_warning": ans.evidence_warning if ans else None,
                "reader_score": ans.reader_score if ans else None,
                "final_score": ans.final_score if ans else 0.0,
                "total_ms": r.timing.total_ms if r.timing else 0.0,
                "knowledge_base_ids": [qk.knowledge_base_id for qk in r.knowledge_bases],
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
        )
    return items


@router.get("/history/{query_id}")
def get_history_detail(
    query_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    r = db.query(QueryRecord).filter(QueryRecord.id == query_id, QueryRecord.user_id == user.id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Query record not found.")
    ans = r.answer
    return {
        "id": r.id,
        "question": r.question,
        "predicted_language": r.predicted_language,
        "answer": ans.answer_text if ans else "",
        "low_confidence": ans.low_confidence if ans else False,
        "evidence_warning": ans.evidence_warning if ans else None,
        "reader_score": ans.reader_score if ans else None,
        "final_score": ans.final_score if ans else 0.0,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "evidence": [
            {
                "rank": e.rank,
                "document_id": e.document_id,
                "document_name": e.document_name,
                "page_number": e.page_number,
                "passage_ref": e.passage_ref,
                "text": e.text,
                "answer_span": e.answer_span,
                "bge_score": e.bge_score,
                "reader_score": e.reader_score,
                "selected": e.selected,
            }
            for e in sorted(r.evidence, key=lambda x: x.rank)
        ],
        "stage_timings_ms": {
            "language_detection_ms": r.timing.language_detection_ms,
            "bm25_retrieval_ms": r.timing.bm25_retrieval_ms,
            "dense_retrieval_ms": r.timing.dense_retrieval_ms,
            "rrf_fusion_ms": r.timing.rrf_fusion_ms,
            "bge_reranking_ms": r.timing.bge_reranking_ms,
            "xlmr_reader_ms": r.timing.xlmr_reader_ms,
            "total_ms": r.timing.total_ms,
        }
        if r.timing
        else None,
    }


@router.delete("/history/{query_id}")
def delete_history(
    query_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    r = db.query(QueryRecord).filter(QueryRecord.id == query_id, QueryRecord.user_id == user.id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Query record not found.")
    db.delete(r)
    db.commit()
    return {"status": "deleted", "query_id": query_id}
