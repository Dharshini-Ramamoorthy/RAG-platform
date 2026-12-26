"""Unified hybrid retrieval + reranking + extractive QA across IndicQA and user KBs."""

import time
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from core import config
from core.security import resolve_safe_path
from models.entities import Document, EmbeddingIndex, KnowledgeBase, Passage
from rag.engine import rag_engine, tokenize_bm25
from rag.llm import answer_with_ollama


def _load_kb_bundle(db: Session, kb_id: int) -> Optional[dict]:
    cached = rag_engine._kb_index_cache.get(kb_id)
    if cached is not None:
        return cached
    active_idx = (
        db.query(EmbeddingIndex)
        .filter(EmbeddingIndex.knowledge_base_id == kb_id, EmbeddingIndex.is_active.is_(True))
        .order_by(EmbeddingIndex.version.desc())
        .first()
    )
    if not active_idx or not active_idx.passage_ids_json:
        return None
    abs_path = resolve_safe_path(config.INDEX_DIR, active_idx.index_relpath)
    if not abs_path.exists():
        return None
    emb = np.ascontiguousarray(np.load(abs_path), dtype=np.float32)
    rows = (
        db.query(Passage, Document.filename)
        .join(Document, Passage.document_id == Document.id)
        .filter(Passage.knowledge_base_id == kb_id)
        .order_by(Passage.id.asc())
        .all()
    )
    row_by_id = {p.id: (p, fname) for p, fname in rows}
    passages_meta: List[dict] = []
    texts: List[str] = []
    langs: List[str] = []
    valid_emb_rows: List[int] = []
    for emb_i, pid in enumerate(active_idx.passage_ids_json):
        if pid not in row_by_id or emb_i >= len(emb):
            continue
        p, fname = row_by_id[pid]
        passages_meta.append(
            {
                "passage_ref": f"kb{kb_id}:p{p.id}",
                "kb_id": kb_id,
                "document_id": p.document_id,
                "document_name": fname,
                "page_number": p.page_number,
                "language": p.language,
                "text": p.text,
            }
        )
        texts.append(p.text)
        langs.append(p.language)
        valid_emb_rows.append(emb_i)

    if not passages_meta:
        return None
    bundle = {
        "meta": passages_meta,
        "texts": texts,
        "langs": np.array(langs),
        "emb": emb[valid_emb_rows],
        "bm25": BM25Okapi([tokenize_bm25(t) for t in texts]),
    }
    rag_engine._kb_index_cache[kb_id] = bundle
    return bundle


def answer_across_kbs(
    db: Session,
    question: str,
    knowledge_bases: List[KnowledgeBase],
    language: str = "auto",
    custom_context: Optional[str] = None,
    retrieval_mode: str = "hybrid",
    rerank: bool = True,
    language_filter: bool = True,
    k_read: int = 2,
    alpha: float = 3.0,
    document_id_filter: Optional[int] = None,
) -> dict:
    """Run the exact IndicQA pipeline across one or more authorized knowledge bases."""
    t_total_start = time.perf_counter()

    t_lang = time.perf_counter()
    pred_lang = language if language != "auto" else rag_engine.predict_language(question)
    lang_ms = round((time.perf_counter() - t_lang) * 1000, 2)

    if custom_context:
        t_reader = time.perf_counter()
        if config.USE_OLLAMA_LLM:
            answerable, llm_ans = answer_with_ollama(question, [custom_context], language=pred_lang)
            reader_ms = round((time.perf_counter() - t_reader) * 1000, 2)
            abstain_reason = None if answerable else "llm_no_answer"
            evidence_warning = (
                None if answerable else "The provided passage does not contain enough information to answer this question."
            )
            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            return {
                "predicted_language": pred_lang,
                "answer": llm_ans if answerable else "",
                "final_score": 1.0 if answerable else 0.0,
                "reader_score": None,
                "selected_rank": 1 if answerable else None,
                "low_confidence": not answerable,
                "evidence_warning": evidence_warning,
                "retrieval_config": {
                    "retrieval_top_n": 0,
                    "bge_top_k": config.BGE_TOP_K,
                    "bge_candidates_sent": 0,
                    "bge_max_length": config.BGE_MAX_LENGTH,
                    "bge_batch_size": config.BGE_BATCH_SIZE,
                    "bge_mode": rag_engine.bge_mode,
                    "answer_mode": f"ollama:{config.OLLAMA_MODEL}",
                    "answerable": answerable,
                    "abstain_reason": abstain_reason,
                    "abstained": not answerable,
                    "reader_skipped": True,
                },
                "passages": [
                    {
                        "rank": 1,
                        "passage_id": "custom",
                        "knowledge_base_id": None,
                        "document_id": None,
                        "document_name": "Custom context",
                        "page_number": None,
                        "text": custom_context,
                        "answer_span": "",
                        "reader_score": None,
                        "bge_score": None,
                        "final_score": 1.0 if answerable else 0.0,
                        "selected": answerable,
                        "answerable": answerable,
                    }
                ],
                "trace": [
                    {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done"},
                    {"title": "2. First-Stage Retrieval", "detail": "Bypassed (custom)", "status": "skipped"},
                    {"title": "3. RRF Fusion", "detail": "Bypassed", "status": "skipped"},
                    {"title": "4. BGE Reranker", "detail": "Bypassed", "status": "skipped"},
                    {"title": "5. Local LLM (Ollama)", "detail": config.OLLAMA_MODEL, "status": "done"},
                    {"title": "6. Grounded Answer", "detail": "Answered" if answerable else "Abstained", "status": "done" if answerable else "skipped"},
                ],
                "stage_timings_ms": {
                    "language_detection_ms": lang_ms,
                    "bm25_retrieval_ms": 0.0,
                    "dense_retrieval_ms": 0.0,
                    "rrf_fusion_ms": 0.0,
                    "bge_reranking_ms": 0.0,
                    "xlmr_reader_ms": reader_ms,
                    "total_ms": total_ms,
                },
                "total_ms": total_ms,
            }

        detail = rag_engine.read_passage_detailed(question, custom_context)
        reader_ms = round((time.perf_counter() - t_reader) * 1000, 2)
        score, span = detail["reader_score"], detail["answer_span"]
        answerable, abstain_reason, evidence_warning = rag_engine.evaluate_answerability(
            span=span,
            reader_score=score,
            span_logit=detail["span_logit"],
            null_diff=detail["null_diff"],
            bge_score=None,
        )
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        return {
            "predicted_language": pred_lang,
            "answer": span if answerable else "",
            "final_score": score if answerable else 0.0,
            "reader_score": score,
            "selected_rank": 1 if answerable else None,
            "low_confidence": not answerable,
            "evidence_warning": evidence_warning,
            "retrieval_config": {
                "retrieval_top_n": 0,
                "bge_top_k": config.BGE_TOP_K,
                "bge_candidates_sent": 0,
                "bge_max_length": config.BGE_MAX_LENGTH,
                "bge_batch_size": config.BGE_BATCH_SIZE,
                "bge_mode": rag_engine.bge_mode,
                "no_answer_bge_threshold": config.NO_ANSWER_BGE_THRESHOLD,
                "no_answer_null_diff_threshold": config.NO_ANSWER_NULL_DIFF_THRESHOLD,
                "no_answer_reader_logit_threshold": config.NO_ANSWER_READER_LOGIT_THRESHOLD,
                "top_bge_score": None,
                "answerable": answerable,
                "abstain_reason": abstain_reason,
                "abstained": not answerable,
                "reader_skipped": False,
                "span_logit": detail["span_logit"],
                "null_logit": detail["null_logit"],
                "null_diff": detail["null_diff"],
                "null_prob": detail["null_prob"],
            },
            "passages": [
                {
                    "rank": 1,
                    "passage_id": "custom",
                    "knowledge_base_id": None,
                    "document_id": None,
                    "document_name": "Custom context",
                    "page_number": None,
                    "text": custom_context,
                    "answer_span": span if answerable else "",
                    "reader_score": score,
                    "bge_score": None,
                    "final_score": score if answerable else 0.0,
                    "selected": answerable,
                    "span_logit": detail["span_logit"],
                    "null_logit": detail["null_logit"],
                    "null_diff": detail["null_diff"],
                    "null_prob": detail["null_prob"],
                    "answerable": answerable,
                }
            ],
            "trace": [
                {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done"},
                {"title": "2. First-Stage Retrieval", "detail": "Bypassed (custom)", "status": "skipped"},
                {"title": "3. RRF Fusion", "detail": "Bypassed", "status": "skipped"},
                {"title": "4. BGE Reranker", "detail": "Bypassed", "status": "skipped"},
                {"title": "5. XLM-R Large Reader", "detail": "Direct context read", "status": "done"},
                {"title": "6. Rank Selection", "detail": "Single passage" if answerable else f"Abstained ({abstain_reason})", "status": "done" if answerable else "skipped"},
            ],
            "stage_timings_ms": {
                "language_detection_ms": lang_ms,
                "bm25_retrieval_ms": 0.0,
                "dense_retrieval_ms": 0.0,
                "rrf_fusion_ms": 0.0,
                "bge_reranking_ms": 0.0,
                "xlmr_reader_ms": reader_ms,
                "total_ms": total_ms,
            },
            "total_ms": total_ms,
        }

    # Assemble candidate pools per authorized KB
    all_meta: List[dict] = []
    bm25_rank_global: List[tuple[float, int]] = []
    dense_rank_global: List[tuple[float, int]] = []

    topn = config.RETRIEVAL_TOP_N
    bm25_ms = 0.0
    dense_ms = 0.0

    q_toks = tokenize_bm25(question)
    q_emb: Optional[np.ndarray] = None
    if retrieval_mode in ("dense", "hybrid") and rag_engine.dense_enc is not None:
        t0 = time.perf_counter()
        q_emb = rag_engine.encode_texts([question], prefix="query: ")
        dense_ms += (time.perf_counter() - t0) * 1000.0

    for kb in knowledge_bases:
        if kb.is_builtin:
            if not rag_engine.passages or rag_engine.passage_emb is None or rag_engine.bm25 is None:
                continue
            if document_id_filter is not None:
                continue
            offset = len(all_meta)
            langs = rag_engine.passage_langs
            allow = (langs == pred_lang) if (language_filter and langs is not None) else np.ones(len(rag_engine.passages), dtype=bool)
            if not allow.any():
                allow = np.ones(len(rag_engine.passages), dtype=bool)

            if retrieval_mode in ("bm25", "hybrid"):
                t0 = time.perf_counter()
                scores = np.where(allow, rag_engine.bm25.get_scores(q_toks), -1e9)
                top_idx = np.argsort(-scores)[:topn]
                for i in top_idx:
                    if allow[i]:
                        bm25_rank_global.append((float(scores[i]), offset + int(i)))
                bm25_ms += (time.perf_counter() - t0) * 1000.0

            if retrieval_mode in ("dense", "hybrid") and q_emb is not None:
                t0 = time.perf_counter()
                scores = np.where(allow, (q_emb @ rag_engine.passage_emb.T)[0], -1e9)
                top_idx = np.argsort(-scores)[:topn]
                for i in top_idx:
                    if allow[i]:
                        dense_rank_global.append((float(scores[i]), offset + int(i)))
                dense_ms += (time.perf_counter() - t0) * 1000.0

            for i, text in enumerate(rag_engine.passages):
                all_meta.append(
                    {
                        "passage_ref": str(i),
                        "kb_id": kb.id,
                        "document_id": None,
                        "document_name": "IndicQA (Built-in)",
                        "page_number": None,
                        "language": str(langs[i]) if langs is not None else "unknown",
                        "text": text,
                    }
                )
        else:
            bundle = _load_kb_bundle(db, kb.id)
            if not bundle:
                continue
            offset = len(all_meta)
            meta_list = bundle["meta"]
            n_kb = len(meta_list)
            allow = np.ones(n_kb, dtype=bool)
            if document_id_filter is not None:
                allow &= np.array([m["document_id"] == document_id_filter for m in meta_list])
            if language_filter and pred_lang != "en":
                lang_allow = bundle["langs"] == pred_lang
                if (allow & lang_allow).any():
                    allow &= lang_allow
            if not allow.any():
                continue

            if retrieval_mode in ("bm25", "hybrid"):
                t0 = time.perf_counter()
                scores = np.where(allow, bundle["bm25"].get_scores(q_toks), -1e9)
                top_idx = np.argsort(-scores)[:topn]
                for i in top_idx:
                    if allow[i]:
                        bm25_rank_global.append((float(scores[i]), offset + int(i)))
                bm25_ms += (time.perf_counter() - t0) * 1000.0

            if retrieval_mode in ("dense", "hybrid") and q_emb is not None:
                t0 = time.perf_counter()
                scores = np.where(allow, (q_emb @ bundle["emb"].T)[0], -1e9)
                top_idx = np.argsort(-scores)[:topn]
                for i in top_idx:
                    if allow[i]:
                        dense_rank_global.append((float(scores[i]), offset + int(i)))
                dense_ms += (time.perf_counter() - t0) * 1000.0

            all_meta.extend(meta_list)

    t_rrf = time.perf_counter()
    rankings: List[List[int]] = []
    if bm25_rank_global:
        bm25_rank_global.sort(key=lambda x: -x[0])
        rankings.append([g for _, g in bm25_rank_global[:topn]])
    if dense_rank_global:
        dense_rank_global.sort(key=lambda x: -x[0])
        rankings.append([g for _, g in dense_rank_global[:topn]])

    rrf: Dict[int, float] = {}
    for r_list in rankings:
        for rank, gid in enumerate(r_list):
            rrf[gid] = rrf.get(gid, 0.0) + 1.0 / (60 + rank + 1)
    cands = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])][:topn]
    bge_scores: List[Optional[float]] = [None] * len(cands)
    rrf_ms = round((time.perf_counter() - t_rrf) * 1000, 2)

    bge_candidates_sent = 0
    bge_ms = 0.0
    if rerank and rag_engine.reranker is not None and cands:
        t0 = time.perf_counter()
        rerank_cands = cands[: config.BGE_TOP_K]
        tail_cands = cands[config.BGE_TOP_K :]
        bge_candidates_sent = len(rerank_cands)
        pairs = [(question, all_meta[i]["text"]) for i in rerank_cands]
        sc_arr = rag_engine.rerank_pairs(pairs)
        order = np.argsort(-sc_arr)
        cands = [rerank_cands[int(j)] for j in order] + tail_cands
        bge_scores = [float(sc_arr[int(j)]) for j in order] + ([None] * len(tail_cands))
        bge_ms = round((time.perf_counter() - t0) * 1000, 2)

    top_bge_score = bge_scores[0] if (rerank and bge_scores and bge_scores[0] is not None) else None

    if (
        rerank
        and config.NO_ANSWER_BGE_THRESHOLD is not None
        and top_bge_score is not None
        and top_bge_score < config.NO_ANSWER_BGE_THRESHOLD
    ):
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        abstained_passages = [
            {
                "rank": r + 1,
                "passage_id": all_meta[gid]["passage_ref"],
                "knowledge_base_id": all_meta[gid]["kb_id"],
                "document_id": all_meta[gid]["document_id"],
                "document_name": all_meta[gid]["document_name"],
                "page_number": all_meta[gid]["page_number"],
                "text": all_meta[gid]["text"],
                "answer_span": "",
                "reader_score": None,
                "bge_score": bge_scores[r],
                "final_score": 0.0,
                "selected": False,
                "answerable": False,
            }
            for r, gid in enumerate(cands[:k_read])
        ]
        return {
            "predicted_language": pred_lang,
            "answer": "",
            "final_score": 0.0,
            "reader_score": None,
            "selected_rank": None,
            "low_confidence": True,
            "evidence_warning": (
                f"No sufficiently relevant supporting passage was found "
                f"(top BGE score {top_bge_score:.4f} < threshold {config.NO_ANSWER_BGE_THRESHOLD:.4f}). "
                f"Reader was skipped."
            ),
            "retrieval_config": {
                "retrieval_top_n": topn,
                "bge_top_k": config.BGE_TOP_K,
                "bge_candidates_sent": bge_candidates_sent,
                "bge_max_length": config.BGE_MAX_LENGTH,
                "bge_batch_size": config.BGE_BATCH_SIZE,
                "bge_mode": rag_engine.bge_mode,
                "no_answer_bge_threshold": config.NO_ANSWER_BGE_THRESHOLD,
                "no_answer_null_diff_threshold": config.NO_ANSWER_NULL_DIFF_THRESHOLD,
                "no_answer_reader_logit_threshold": config.NO_ANSWER_READER_LOGIT_THRESHOLD,
                "top_bge_score": top_bge_score,
                "answerable": False,
                "abstain_reason": "bge_below_threshold",
                "abstained": True,
                "reader_skipped": True,
            },
            "passages": abstained_passages,
            "trace": [
                {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done" if language_filter else "skipped"},
                {"title": "2. First-Stage Retrieval", "detail": f"Mode: {retrieval_mode} (top-{topn})", "status": "done"},
                {"title": "3. RRF Fusion", "detail": "k_rrf = 60" if retrieval_mode == "hybrid" else "Single retriever", "status": "done" if retrieval_mode == "hybrid" else "skipped"},
                {"title": "4. BGE Reranker", "detail": f"top={top_bge_score:.4f} < {config.NO_ANSWER_BGE_THRESHOLD:.4f} (abstained)", "status": "done"},
                {"title": "5. XLM-R Large Reader", "detail": "Skipped (insufficient evidence)", "status": "skipped"},
                {"title": "6. Rank Selection", "detail": "Abstained", "status": "skipped"},
            ],
            "stage_timings_ms": {
                "language_detection_ms": lang_ms,
                "bm25_retrieval_ms": round(bm25_ms, 2),
                "dense_retrieval_ms": round(dense_ms, 2),
                "rrf_fusion_ms": rrf_ms,
                "bge_reranking_ms": bge_ms,
                "xlmr_reader_ms": 0.0,
                "total_ms": total_ms,
            },
            "total_ms": total_ms,
        }

    if config.USE_OLLAMA_LLM and cands:
        t_reader = time.perf_counter()
        top_gids = cands[:k_read]
        top_texts = [all_meta[gid]["text"] for gid in top_gids]
        answerable, llm_ans = answer_with_ollama(question, top_texts, language=pred_lang)
        reader_ms = round((time.perf_counter() - t_reader) * 1000, 2)
        abstain_reason = None if answerable else "llm_no_answer"
        evidence_warning = (
            None if answerable else "The retrieved passages do not contain enough information to answer this question."
        )
        passage_results = [
            {
                "rank": r + 1,
                "passage_id": all_meta[gid]["passage_ref"],
                "knowledge_base_id": all_meta[gid]["kb_id"],
                "document_id": all_meta[gid]["document_id"],
                "document_name": all_meta[gid]["document_name"],
                "page_number": all_meta[gid]["page_number"],
                "text": all_meta[gid]["text"],
                "answer_span": "",
                "reader_score": None,
                "bge_score": bge_scores[r],
                "final_score": 1.0 if (answerable and r == 0) else 0.0,
                "selected": bool(answerable and r == 0),
                "answerable": answerable,
            }
            for r, gid in enumerate(top_gids)
        ]
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        return {
            "predicted_language": pred_lang,
            "answer": llm_ans if answerable else "",
            "final_score": 1.0 if answerable else 0.0,
            "reader_score": None,
            "selected_rank": 1 if answerable else None,
            "low_confidence": not answerable,
            "evidence_warning": evidence_warning,
            "retrieval_config": {
                "retrieval_top_n": topn,
                "bge_top_k": config.BGE_TOP_K,
                "bge_candidates_sent": bge_candidates_sent,
                "bge_max_length": config.BGE_MAX_LENGTH,
                "bge_batch_size": config.BGE_BATCH_SIZE,
                "bge_mode": rag_engine.bge_mode,
                "answer_mode": f"ollama:{config.OLLAMA_MODEL}",
                "top_bge_score": top_bge_score,
                "answerable": answerable,
                "abstain_reason": abstain_reason,
                "abstained": not answerable,
                "reader_skipped": True,
            },
            "passages": passage_results,
            "trace": [
                {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done" if language_filter else "skipped"},
                {"title": "2. First-Stage Retrieval", "detail": f"Mode: {retrieval_mode} (top-{topn})", "status": "done"},
                {"title": "3. RRF Fusion", "detail": "k_rrf = 60" if retrieval_mode == "hybrid" else "Single retriever", "status": "done" if retrieval_mode == "hybrid" else "skipped"},
                {"title": "4. BGE Reranker", "detail": f"bge-reranker-v2-m3 (top-{bge_candidates_sent}, max_len={config.BGE_MAX_LENGTH})" if rerank else "Disabled", "status": "done" if rerank else "skipped"},
                {"title": "5. Local LLM (Ollama)", "detail": config.OLLAMA_MODEL, "status": "done"},
                {"title": "6. Grounded Answer", "detail": "Answered" if answerable else "Abstained", "status": "done" if answerable else "skipped"},
            ],
            "stage_timings_ms": {
                "language_detection_ms": lang_ms,
                "bm25_retrieval_ms": round(bm25_ms, 2),
                "dense_retrieval_ms": round(dense_ms, 2),
                "rrf_fusion_ms": rrf_ms,
                "bge_reranking_ms": bge_ms,
                "xlmr_reader_ms": reader_ms,
                "total_ms": total_ms,
            },
            "total_ms": total_ms,
        }

    t_reader = time.perf_counter()
    passage_results = []
    best_final, best_idx = -1.0, 0
    best_ans_final, best_ans_idx = -1.0, None

    for rank_idx, gid in enumerate(cands[:k_read]):
        r = rank_idx + 1
        meta = all_meta[gid]
        detail = rag_engine.read_passage_detailed(question, meta["text"])
        r_score, span = detail["reader_score"], detail["answer_span"]
        p_bge = bge_scores[rank_idx]
        p_ans, p_reason, p_warn = rag_engine.evaluate_answerability(
            span=span,
            reader_score=r_score,
            span_logit=detail["span_logit"],
            null_diff=detail["null_diff"],
            bge_score=p_bge,
        )
        f_score = r_score / (1.0 + alpha * (r - 1))
        if f_score > best_final:
            best_final, best_idx = f_score, rank_idx
        if p_ans and f_score > best_ans_final:
            best_ans_final, best_ans_idx = f_score, rank_idx
        passage_results.append(
            {
                "rank": r,
                "passage_id": meta["passage_ref"],
                "knowledge_base_id": meta["kb_id"],
                "document_id": meta["document_id"],
                "document_name": meta["document_name"],
                "page_number": meta["page_number"],
                "text": meta["text"],
                "answer_span": span if p_ans else "",
                "reader_score": r_score,
                "bge_score": p_bge,
                "final_score": f_score if p_ans else 0.0,
                "selected": False,
                "span_logit": detail["span_logit"],
                "null_logit": detail["null_logit"],
                "null_diff": detail["null_diff"],
                "null_prob": detail["null_prob"],
                "answerable": p_ans,
                "_reason": p_reason,
                "_warning": p_warn,
            }
        )
    reader_ms = round((time.perf_counter() - t_reader) * 1000, 2)

    if best_ans_idx is not None:
        passage_results[best_ans_idx]["selected"] = True
        winner = passage_results[best_ans_idx]
        answerable, abstain_reason, evidence_warning = True, None, None
    elif passage_results:
        winner = passage_results[best_idx]
        answerable = False
        abstain_reason = winner.get("_reason") or "no_answerable_passage"
        evidence_warning = winner.get("_warning") or "No answer found in the provided passages."
    else:
        winner = {"answer_span": "", "final_score": 0.0, "reader_score": 0.0, "rank": None}
        answerable = False
        abstain_reason = "no_passages_retrieved"
        evidence_warning = "No passages were found in the selected knowledge bases."

    for p in passage_results:
        p.pop("_reason", None)
        p.pop("_warning", None)

    total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
    return {
        "predicted_language": pred_lang,
        "answer": winner["answer_span"] if answerable else "",
        "final_score": winner["final_score"] if answerable else 0.0,
        "reader_score": winner["reader_score"],
        "selected_rank": winner["rank"] if answerable else None,
        "low_confidence": not answerable,
        "evidence_warning": evidence_warning,
        "retrieval_config": {
            "retrieval_top_n": topn,
            "bge_top_k": config.BGE_TOP_K,
            "bge_candidates_sent": bge_candidates_sent,
            "bge_max_length": config.BGE_MAX_LENGTH,
            "bge_batch_size": config.BGE_BATCH_SIZE,
            "bge_mode": rag_engine.bge_mode,
            "no_answer_bge_threshold": config.NO_ANSWER_BGE_THRESHOLD,
            "no_answer_null_diff_threshold": config.NO_ANSWER_NULL_DIFF_THRESHOLD,
            "no_answer_reader_logit_threshold": config.NO_ANSWER_READER_LOGIT_THRESHOLD,
            "top_bge_score": top_bge_score,
            "answerable": answerable,
            "abstain_reason": abstain_reason,
            "abstained": not answerable,
            "reader_skipped": False,
            "span_logit": winner.get("span_logit"),
            "null_logit": winner.get("null_logit"),
            "null_diff": winner.get("null_diff"),
            "null_prob": winner.get("null_prob"),
        },
        "passages": passage_results,
        "trace": [
            {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done" if language_filter else "skipped"},
            {"title": "2. First-Stage Retrieval", "detail": f"Mode: {retrieval_mode} (top-{topn})", "status": "done"},
            {"title": "3. RRF Fusion", "detail": "k_rrf = 60" if retrieval_mode == "hybrid" else "Single retriever", "status": "done" if retrieval_mode == "hybrid" else "skipped"},
            {"title": "4. BGE Reranker", "detail": f"bge-reranker-v2-m3 (top-{bge_candidates_sent}, max_len={config.BGE_MAX_LENGTH})" if rerank else "Disabled", "status": "done" if rerank else "skipped"},
            {"title": "5. XLM-R Large Reader", "detail": f"k_read = {k_read}", "status": "done"},
            {"title": "6. Rank Selection", "detail": f"alpha = {alpha:.1f}" if answerable else f"Abstained ({abstain_reason})", "status": "done" if answerable else "skipped"},
        ],
        "stage_timings_ms": {
            "language_detection_ms": lang_ms,
            "bm25_retrieval_ms": round(bm25_ms, 2),
            "dense_retrieval_ms": round(dense_ms, 2),
            "rrf_fusion_ms": rrf_ms,
            "bge_reranking_ms": bge_ms,
            "xlmr_reader_ms": reader_ms,
            "total_ms": total_ms,
        },
        "total_ms": total_ms,
    }
