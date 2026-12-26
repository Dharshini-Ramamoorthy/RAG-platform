"""Document Intelligence, Evaluation Centre, Notifications, and Admin Dashboard routes."""

import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sqlalchemy import func
from sqlalchemy.orm import Session

from core import config
from core.dependencies import get_current_user, require_admin, require_kb_access
from database.session import get_db
from models.entities import (
    AuditLog,
    Document,
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationResult,
    EvaluationRun,
    IngestionJob,
    KnowledgeBase,
    Notification,
    Passage,
    User,
    Workspace,
)
from rag.engine import rag_engine, tokenize_bm25
from rag.service import answer_across_kbs

router = APIRouter(prefix="/api/v1", tags=["platform"])


# ---------------------------------------------------------------------------
# Document Intelligence (extractive, no generative AI)
# ---------------------------------------------------------------------------
class DocSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class DocCompareRequest(BaseModel):
    doc_a_id: int
    doc_b_id: int
    topic: str = Field(min_length=1)


def _extractive_facts(text: str) -> dict:
    emails = sorted(set(re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)))
    urls = sorted(
        set(
            re.findall(
                r"\b(?:https?://[^\s,;|)]+|(?:www\.|github\.com/|linkedin\.com/|leetcode\.com/)[^\s,;|)]+)",
                text,
                flags=re.IGNORECASE,
            )
        )
    )
    dates = sorted(set(re.findall(r"\b(?:1[89]\d{2}|20\d{2}|21\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", text)))
    numbers = sorted(set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", text)))[:30]
    # Simple sentence scoring for extractive summary (no generative model)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if len(s.strip()) > 30]
    if not sentences:
        return {"summary": text[:400], "emails": emails[:20], "urls": urls[:20], "dates": dates, "numbers": numbers}
    toks_per_sent = [tokenize_bm25(s) for s in sentences]
    freq = Counter(t for ts in toks_per_sent for t in ts if len(t) > 2)
    scored = []
    for idx, (s, ts) in enumerate(zip(sentences, toks_per_sent)):
        sc = sum(freq[t] for t in set(ts)) / max(1, len(ts) ** 0.5)
        scored.append((sc, idx, s))
    top_sents = sorted(sorted(scored, reverse=True)[:4], key=lambda x: x[1])
    return {
        "summary": " ".join(s for _, _, s in top_sents),
        "emails": emails[:20],
        "urls": urls[:20],
        "dates": dates[:20],
        "numbers": numbers[:20],
    }


@router.get("/intelligence/documents/{doc_id}/overview")
def document_overview(doc_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    require_kb_access(db, doc.knowledge_base_id, user, min_role="viewer")
    passages = (
        db.query(Passage)
        .filter(Passage.document_id == doc.id)
        .order_by(Passage.chunk_index.asc())
        .all()
    )
    full_text = "\n\n".join(p.text for p in passages)
    facts = _extractive_facts(full_text)
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "detected_language": doc.detected_language,
        "page_count": doc.page_count,
        "passage_count": len(passages),
        "summary_method": "extractive_term_centrality",
        **facts,
    }


@router.post("/intelligence/documents/{doc_id}/search")
def search_within_document(
    doc_id: int,
    req: DocSearchRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    require_kb_access(db, doc.knowledge_base_id, user, min_role="viewer")
    passages = db.query(Passage).filter(Passage.document_id == doc.id).order_by(Passage.chunk_index.asc()).all()
    if not passages:
        return {"document_id": doc.id, "matches": []}
    q_toks = tokenize_bm25(req.query)
    q_set = set(q_toks)
    doc_toks = [tokenize_bm25(p.text) for p in passages]
    bm25 = BM25Okapi(doc_toks)
    scores = bm25.get_scores(q_toks)
    top_idx = np.argsort(-scores)[: req.top_k]
    matches = []
    for i in top_idx:
        idx = int(i)
        # BM25Okapi IDF can be <= 0 when a document has only 1-2 passages containing the term.
        has_overlap = bool(q_set & set(doc_toks[idx]))
        if scores[idx] > 0 or has_overlap:
            matches.append(
                {
                    "passage_id": passages[idx].id,
                    "chunk_index": passages[idx].chunk_index,
                    "page_number": passages[idx].page_number,
                    "bm25_score": round(float(scores[idx]), 4),
                    "text": passages[idx].text,
                }
            )
    return {
        "document_id": doc.id,
        "query": req.query,
        "matches": matches,
    }


@router.post("/intelligence/compare")
def compare_documents(
    req: DocCompareRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    doc_a = db.get(Document, req.doc_a_id)
    doc_b = db.get(Document, req.doc_b_id)
    if not doc_a or not doc_b:
        raise HTTPException(status_code=404, detail="One or both documents not found.")
    require_kb_access(db, doc_a.knowledge_base_id, user, min_role="viewer")
    require_kb_access(db, doc_b.knowledge_base_id, user, min_role="viewer")

    def _top_evidence(doc: Document):
        ps = db.query(Passage).filter(Passage.document_id == doc.id).all()
        if not ps:
            return []
        bm25 = BM25Okapi([tokenize_bm25(p.text) for p in ps])
        sc = bm25.get_scores(tokenize_bm25(req.topic))
        idx = np.argsort(-sc)[:3]
        return [
            {
                "page_number": ps[int(i)].page_number,
                "score": round(float(sc[int(i)]), 4),
                "text": ps[int(i)].text,
            }
            for i in idx
        ]

    return {
        "topic": req.topic,
        "doc_a": {"id": doc_a.id, "filename": doc_a.filename, "evidence": _top_evidence(doc_a)},
        "doc_b": {"id": doc_b.id, "filename": doc_b.filename, "evidence": _top_evidence(doc_b)},
    }


# ---------------------------------------------------------------------------
# Evaluation Centre (real metrics only; never fabricates results)
# ---------------------------------------------------------------------------
class EvalDatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=180)
    description: Optional[str] = None
    workspace_id: Optional[int] = None


class EvalQuestionCreate(BaseModel):
    language: str = "en"
    question: str = Field(min_length=1)
    expected_answers: List[str] = Field(default_factory=list)
    context: Optional[str] = None
    gold_passage_ref: Optional[str] = None
    is_answerable: bool = True


class EvalRunRequest(BaseModel):
    knowledge_base_id: Optional[int] = None
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank: bool = True


def _compute_em_f1(pred: str, golds: List[str]) -> tuple[float, float]:
    p_toks = tokenize_bm25(pred)
    p_norm = " ".join(p_toks)
    if not golds:
        return (1.0 if not p_toks else 0.0), (1.0 if not p_toks else 0.0)
    em = 1.0 if any(p_norm == " ".join(tokenize_bm25(g)) for g in golds) else 0.0
    if not p_toks:
        return em, 0.0
    pc = Counter(p_toks)
    best_f1 = 0.0
    for g in golds:
        g_toks = tokenize_bm25(g)
        if not g_toks:
            continue
        common = sum((pc & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
    return em, best_f1


@router.get("/evaluation/datasets")
def list_eval_datasets(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    ds = db.query(EvaluationDataset).order_by(EvaluationDataset.id.desc()).all()
    return [
        {
            "id": d.id,
            "name": d.name,
            "description": d.description,
            "question_count": len(d.questions),
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in ds
    ]


@router.post("/evaluation/datasets", status_code=201)
def create_eval_dataset(
    req: EvalDatasetCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    d = EvaluationDataset(
        name=req.name.strip(),
        description=req.description,
        workspace_id=req.workspace_id,
        created_by_id=user.id,
    )
    db.add(d)
    db.commit()
    db.refresh(d)
    return {"id": d.id, "name": d.name, "description": d.description, "question_count": 0}


@router.post("/evaluation/datasets/{dataset_id}/questions", status_code=201)
def add_eval_question(
    dataset_id: int,
    req: EvalQuestionCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ds = db.get(EvaluationDataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Evaluation dataset not found.")
    q = EvaluationQuestion(
        dataset_id=ds.id,
        language=req.language,
        question=req.question,
        expected_answers=req.expected_answers,
        context=req.context,
        gold_passage_ref=req.gold_passage_ref,
        is_answerable=req.is_answerable,
    )
    db.add(q)
    db.commit()
    db.refresh(q)
    return {"id": q.id, "dataset_id": ds.id, "question": q.question}


@router.post("/evaluation/datasets/{dataset_id}/run")
def run_evaluation(
    dataset_id: int,
    req: EvalRunRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    ds = db.get(EvaluationDataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Evaluation dataset not found.")
    if not ds.questions:
        raise HTTPException(status_code=400, detail="Dataset has no evaluation questions.")

    kbs: List[KnowledgeBase] = []
    if req.knowledge_base_id is not None:
        kbs.append(require_kb_access(db, req.knowledge_base_id, user, min_role="viewer"))
    else:
        builtin = db.query(KnowledgeBase).filter(KnowledgeBase.slug == config.BUILTIN_INDICQA_SLUG).first()
        if builtin:
            kbs.append(builtin)

    run = EvaluationRun(
        dataset_id=ds.id,
        knowledge_base_id=req.knowledge_base_id,
        run_by_id=user.id,
        config_json={"retrieval_mode": req.retrieval_mode, "rerank": req.rerank, "bge_top_k": config.BGE_TOP_K},
        status="running",
        summary_json={},
    )
    db.add(run)
    db.flush()

    by_lang: Dict[str, List[dict]] = defaultdict(list)
    all_rows: List[dict] = []
    for q in ds.questions:
        res = answer_across_kbs(
            db=db,
            question=q.question,
            knowledge_bases=kbs,
            language=q.language,
            custom_context=q.context,
            retrieval_mode=req.retrieval_mode,
            rerank=req.rerank,
        )
        pred_ans = res["answer"]
        pred_answerable = not res["low_confidence"]
        em, f1 = _compute_em_f1(pred_ans, q.expected_answers)
        r5 = r10 = mrr = None
        if q.gold_passage_ref:
            refs = [str(p["passage_id"]) for p in res["passages"]]
            r5 = 1.0 if q.gold_passage_ref in refs[:5] else 0.0
            r10 = 1.0 if q.gold_passage_ref in refs[:10] else 0.0
            if q.gold_passage_ref in refs:
                mrr = 1.0 / (refs.index(q.gold_passage_ref) + 1)
            else:
                mrr = 0.0

        tm = res["stage_timings_ms"]
        retrieval_ms = tm["bm25_retrieval_ms"] + tm["dense_retrieval_ms"] + tm["rrf_fusion_ms"]
        db.add(
            EvaluationResult(
                run_id=run.id,
                question_id=q.id,
                language=q.language,
                predicted_answer=pred_ans,
                predicted_answerable=pred_answerable,
                exact_match=em,
                token_f1=f1,
                recall_at_5=r5,
                recall_at_10=r10,
                mrr=mrr,
                retrieval_ms=retrieval_ms,
                rerank_ms=tm["bge_reranking_ms"],
                reader_ms=tm["xlmr_reader_ms"],
            )
        )
        row = {
            "language": q.language,
            "is_answerable": q.is_answerable,
            "pred_answerable": pred_answerable,
            "em": em,
            "f1": f1,
            "r5": r5,
            "r10": r10,
            "mrr": mrr,
            "retrieval_ms": retrieval_ms,
            "rerank_ms": tm["bge_reranking_ms"],
            "reader_ms": tm["xlmr_reader_ms"],
        }
        all_rows.append(row)
        by_lang[q.language].append(row)

    def _agg(rows: List[dict]) -> dict:
        n = len(rows)
        unans = [r for r in rows if not r["is_answerable"]]
        r5s = [r["r5"] for r in rows if r["r5"] is not None]
        r10s = [r["r10"] for r in rows if r["r10"] is not None]
        mrrs = [r["mrr"] for r in rows if r["mrr"] is not None]
        return {
            "n": n,
            "exact_match": round(sum(r["em"] for r in rows) / n, 4),
            "token_f1": round(sum(r["f1"] for r in rows) / n, 4),
            "answerability_accuracy": round(sum(1 for r in rows if r["is_answerable"] == r["pred_answerable"]) / n, 4),
            "false_answer_rate": round(sum(1 for r in unans if r["pred_answerable"]) / len(unans), 4) if unans else None,
            "recall_at_5": round(sum(r5s) / len(r5s), 4) if r5s else None,
            "recall_at_10": round(sum(r10s) / len(r10s), 4) if r10s else None,
            "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else None,
            "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / n, 2),
            "avg_rerank_ms": round(sum(r["rerank_ms"] for r in rows) / n, 2),
            "avg_reader_ms": round(sum(r["reader_ms"] for r in rows) / n, 2),
        }

    summary = {"overall": _agg(all_rows), "by_language": {lg: _agg(rs) for lg, rs in sorted(by_lang.items())}}
    run.status = "completed"
    run.summary_json = summary
    db.commit()
    return {"run_id": run.id, "dataset_id": ds.id, "summary": summary}


@router.get("/evaluation/runs")
def list_eval_runs(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    runs = db.query(EvaluationRun).order_by(EvaluationRun.id.desc()).limit(30).all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "status": r.status,
            "config": r.config_json,
            "summary": r.summary_json,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------
@router.get("/notifications")
def list_notifications(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    items = (
        db.query(Notification)
        .filter(Notification.user_id == user.id)
        .order_by(Notification.created_at.desc())
        .limit(30)
        .all()
    )
    return [
        {
            "id": n.id,
            "title": n.title,
            "message": n.message,
            "level": n.level,
            "is_read": n.is_read,
            "created_at": n.created_at.isoformat() if n.created_at else None,
        }
        for n in items
    ]


# ---------------------------------------------------------------------------
# Admin Dashboard (backend-protected)
# ---------------------------------------------------------------------------
@router.get("/admin/overview")
def admin_overview(db: Session = Depends(get_db), _admin: User = Depends(require_admin)):
    total_storage = db.query(func.coalesce(func.sum(Document.file_size_bytes), 0)).scalar() or 0
    failed_jobs = (
        db.query(IngestionJob)
        .filter(IngestionJob.status == "failed")
        .order_by(IngestionJob.created_at.desc())
        .limit(20)
        .all()
    )
    users = db.query(User).order_by(User.id.asc()).all()
    audit_logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(50).all()
    return {
        "counts": {
            "users": db.query(User).count(),
            "workspaces": db.query(Workspace).count(),
            "knowledge_bases": db.query(KnowledgeBase).count(),
            "documents": db.query(Document).count(),
            "passages": db.query(Passage).count(),
            "failed_jobs": db.query(IngestionJob).filter(IngestionJob.status == "failed").count(),
        },
        "storage_used_bytes": int(total_storage),
        "model_status": {
            "device": rag_engine.device,
            "bge_mode": rag_engine.bge_mode,
            "bge_top_k": config.BGE_TOP_K,
            "bge_max_length": config.BGE_MAX_LENGTH,
            "bge_batch_size": config.BGE_BATCH_SIZE,
            "reader_loaded": rag_engine.reader is not None,
            "dense_loaded": rag_engine.dense_enc is not None,
            "reranker_loaded": rag_engine.reranker is not None,
            "builtin_corpus_size": len(rag_engine.passages),
            "startup_errors": rag_engine.startup_errors,
        },
        "users": [
            {
                "id": u.id,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in users
        ],
        "failed_jobs": [
            {
                "id": j.id,
                "document_id": j.document_id,
                "knowledge_base_id": j.knowledge_base_id,
                "error_message": j.error_message,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in failed_jobs
        ],
        "audit_logs": [
            {
                "id": a.id,
                "user_id": a.user_id,
                "action": a.action,
                "resource_type": a.resource_type,
                "resource_id": a.resource_id,
                "details": a.details_json,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in audit_logs
        ],
    }


@router.patch("/admin/users/{target_user_id}/status")
def admin_toggle_user(
    target_user_id: int,
    is_active: bool = Query(...),
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    u = db.get(User, target_user_id)
    if not u:
        raise HTTPException(status_code=404, detail="User not found.")
    if u.id == admin.id and not is_active:
        raise HTTPException(status_code=400, detail="Cannot deactivate your own admin account.")
    u.is_active = is_active
    db.commit()
    return {"id": u.id, "is_active": u.is_active}
