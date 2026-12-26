"""
Evaluation and diagnostics script for the IndicQA Language-Aware Hybrid RAG pipeline.

Compares retrieval/reranking configurations (e.g. BGE top-30 vs top-15) on identical
held-out test questions across all 11 Indic languages without modifying the split
or tuning on test data.

Reports:
  - Exact Match (EM) and token-level F1 (Unicode Indic-aware tokenization)
  - Retrieval Recall@5, Recall@10, Recall@15 (when gold passage ID is available)
  - Average per-stage latency in ms (language ID, BM25, dense, RRF, BGE, reader, total)
  - Per-language breakdown and overall comparison delta table

Usage (from backend/ with venv active):
  python evaluate.py --per-lang 5 --compare-top-k 30 15
  python evaluate.py --per-lang 0 --compare-top-k 30 15 --save-report eval_report.json
  python evaluate.py --questions-json my_test_questions.json --compare-top-k 30 15
"""

import argparse
import json
import random
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import app as rag_app

LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "or", "pa", "as"]
SEED = 42


def normalize_answer(text: str) -> str:
    """Normalize text for EM/F1 while preserving Indic characters and combining marks."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.lower().strip())
    tokens = rag_app.tokenize_bm25(text)
    return " ".join(tokens)


def compute_em(pred: str, golds: List[str]) -> float:
    p = normalize_answer(pred)
    return 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0


def compute_f1(pred: str, golds: List[str]) -> float:
    p_toks = rag_app.tokenize_bm25(pred)
    if not p_toks:
        return 1.0 if any(not rag_app.tokenize_bm25(g) for g in golds) else 0.0

    best = 0.0
    p_counter = Counter(p_toks)
    for g in golds:
        g_toks = rag_app.tokenize_bm25(g)
        if not g_toks:
            continue
        common = sum((p_counter & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def clean_answers(ctx: str, texts, starts):
    new_t, new_s = [], []
    for t, s in zip(texts, starts):
        if not t.strip():
            continue
        if ctx[s : s + len(t)] == t:
            new_t.append(t)
            new_s.append(s)
        else:
            j = ctx.find(t)
            if j >= 0:
                new_t.append(t)
                new_s.append(j)
    return new_t, new_s


def load_held_out_test_split(per_lang: int, seed: int = SEED) -> List[dict]:
    """Reproduce prepare_data.py's exact passage-level split (SEED=42) and return test rows."""
    import pandas as pd
    from datasets import load_dataset

    random.seed(seed)
    np.random.seed(seed)

    rows = []
    for lg in LANGS:
        d = load_dataset(
            "ai4bharat/IndicQA",
            data_files=f"indicqa.{lg}/test/*.parquet",
            revision="refs/convert/parquet",
        )
        for split in d.keys():
            for ex in d[split]:
                nt, ns = clean_answers(
                    ex["context"],
                    ex["answers"]["text"],
                    ex["answers"]["answer_start"],
                )
                if not nt:
                    continue
                rows.append(
                    {
                        "lang": lg,
                        "question": ex["question"],
                        "context": ex["context"],
                        "answers": nt,
                    }
                )

    df = pd.DataFrame(rows)
    passages = sorted(df.context.unique())
    pid_map = {c: i for i, c in enumerate(passages)}
    df["gold"] = df.context.map(pid_map)

    perm = np.random.permutation(len(passages))
    n = len(passages)
    split_of = {}
    for r, i in enumerate(perm):
        split_of[int(i)] = "train" if r < 0.7 * n else ("val" if r < 0.8 * n else "test")
    df["split"] = df.gold.map(split_of)

    # Map gold passage IDs to the loaded corpus.json index if corpus matches
    corpus_pid = {p: i for i, p in enumerate(rag_app.state.passages)}

    test_df = df[df.split == "test"].copy()
    selected: List[dict] = []
    for lg in LANGS:
        sub = test_df[test_df.lang == lg]
        if per_lang > 0 and len(sub) > per_lang:
            sub = sub.sample(n=per_lang, random_state=seed)
        for _, row in sub.iterrows():
            selected.append(
                {
                    "lang": lg,
                    "question": row["question"],
                    "answers": row["answers"],
                    "gold_pid": corpus_pid.get(row["context"]),
                }
            )
    return selected


def load_questions_from_json(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    out = []
    for ex in items:
        ans = ex.get("answers", [])
        if isinstance(ans, str):
            ans = [ans]
        out.append(
            {
                "lang": ex.get("lang", "unknown"),
                "question": ex["question"],
                "answers": ans,
                "gold_pid": ex.get("gold_pid"),
            }
        )
    return out


def run_single_question(
    item: dict,
    bge_top_k: int,
    retrieval_mode: str = "hybrid",
    rerank: bool = True,
    language_filter: bool = True,
    k_read: int = 2,
    alpha: float = 3.0,
) -> dict:
    """Run the production pipeline for one question with a chosen BGE candidate count."""
    state = rag_app.state
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    pred_lang = rag_app.predict_language(item["question"])
    lang_ms = (time.perf_counter() - t0) * 1000.0

    n = len(state.passages)
    if language_filter:
        allow = state.passage_langs == pred_lang
        if not allow.any():
            allow = np.ones(n, dtype=bool)
    else:
        allow = np.ones(n, dtype=bool)

    topn = rag_app.RETRIEVAL_TOP_N
    rankings = []

    bm25_ms = 0.0
    if retrieval_mode in ("bm25", "hybrid"):
        t0 = time.perf_counter()
        q_toks = rag_app.tokenize_bm25(item["question"])
        s = np.where(allow, state.bm25.get_scores(q_toks), -1e9)
        idx = np.argsort(-s)[:topn]
        rankings.append(idx[allow[idx]])
        bm25_ms = (time.perf_counter() - t0) * 1000.0

    dense_ms = 0.0
    if retrieval_mode in ("dense", "hybrid"):
        t0 = time.perf_counter()
        with torch.inference_mode():
            q_emb = state.dense_enc.encode(
                ["query: " + item["question"]],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        dense_scores = (q_emb @ state.passage_emb.T)[0]
        s = np.where(allow, dense_scores, -1e9)
        idx = np.argsort(-s)[:topn]
        rankings.append(idx[allow[idx]])
        dense_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rrf: Dict[int, float] = {}
    for r_list in rankings:
        for rank, idx in enumerate(r_list):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
    cands = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])][:topn]
    rrf_ms = (time.perf_counter() - t0) * 1000.0

    bge_ms = 0.0
    if rerank and state.reranker is not None and cands:
        t0 = time.perf_counter()
        rerank_cands = cands[:bge_top_k]
        tail_cands = cands[bge_top_k:]
        pairs = [(item["question"], state.passages[i]) for i in rerank_cands]
        with torch.inference_mode():
            sc = state.reranker.predict(
                pairs, batch_size=rag_app.BGE_BATCH_SIZE, show_progress_bar=False
            )
        order = np.argsort(-np.asarray(sc, dtype=np.float32))
        cands = [rerank_cands[j] for j in order] + tail_cands
        bge_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    top_k = cands[:k_read]
    best_final, best_span = -1.0, ""
    for rank_idx, pid in enumerate(top_k):
        r = rank_idx + 1
        r_score, span = rag_app.read_passage(item["question"], state.passages[pid])
        f_score = r_score / (1.0 + alpha * (r - 1))
        if f_score > best_final:
            best_final = f_score
            best_span = span
    reader_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t_total) * 1000.0

    gold_pid = item.get("gold_pid")
    return {
        "lang": item["lang"],
        "pred_lang": pred_lang,
        "lang_correct": pred_lang == item["lang"],
        "em": compute_em(best_span, item["answers"]),
        "f1": compute_f1(best_span, item["answers"]),
        "r5": (1.0 if gold_pid in cands[:5] else 0.0) if gold_pid is not None else None,
        "r10": (1.0 if gold_pid in cands[:10] else 0.0) if gold_pid is not None else None,
        "r15": (1.0 if gold_pid in cands[:15] else 0.0) if gold_pid is not None else None,
        "timings_ms": {
            "language_detection_ms": lang_ms,
            "bm25_retrieval_ms": bm25_ms,
            "dense_retrieval_ms": dense_ms,
            "rrf_fusion_ms": rrf_ms,
            "bge_reranking_ms": bge_ms,
            "xlmr_reader_ms": reader_ms,
            "total_ms": total_ms,
        },
    }


def _avg(values: List[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


def aggregate_results(records: List[dict]) -> dict:
    timing_keys = [
        "language_detection_ms",
        "bm25_retrieval_ms",
        "dense_retrieval_ms",
        "rrf_fusion_ms",
        "bge_reranking_ms",
        "xlmr_reader_ms",
        "total_ms",
    ]

    def _summarize(group: List[dict]) -> dict:
        r5 = [x["r5"] for x in group if x["r5"] is not None]
        r10 = [x["r10"] for x in group if x["r10"] is not None]
        r15 = [x["r15"] for x in group if x["r15"] is not None]
        return {
            "n": len(group),
            "em": _avg([x["em"] for x in group]),
            "f1": _avg([x["f1"] for x in group]),
            "recall_at_5": _avg(r5),
            "recall_at_10": _avg(r10),
            "recall_at_15": _avg(r15),
            "lang_acc": _avg([1.0 if x["lang_correct"] else 0.0 for x in group]),
            "avg_timings_ms": {k: _avg([x["timings_ms"][k] for x in group]) for k in timing_keys},
        }

    by_lang: Dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        by_lang[rec["lang"]].append(rec)

    return {
        "overall": _summarize(records),
        "by_lang": {lg: _summarize(by_lang[lg]) for lg in sorted(by_lang.keys())},
    }


def _fmt_pct(v: Optional[float]) -> str:
    return "  n/a " if v is None else f"{v * 100:5.1f}%"


def _fmt_ms(v: Optional[float]) -> str:
    return "   n/a" if v is None else f"{v:7.1f}"


def print_summary(label: str, summary: dict) -> None:
    ov = summary["overall"]
    tm = ov["avg_timings_ms"]
    print(f"\n=== {label} (n={ov['n']}) ===")
    print(
        f"Overall: EM={_fmt_pct(ov['em'])} | F1={_fmt_pct(ov['f1'])} | "
        f"R@5={_fmt_pct(ov['recall_at_5'])} | R@10={_fmt_pct(ov['recall_at_10'])} | "
        f"R@15={_fmt_pct(ov['recall_at_15'])} | LangAcc={_fmt_pct(ov['lang_acc'])}"
    )
    print(
        "Avg Latency (ms): "
        f"lang={_fmt_ms(tm['language_detection_ms'])} | bm25={_fmt_ms(tm['bm25_retrieval_ms'])} | "
        f"dense={_fmt_ms(tm['dense_retrieval_ms'])} | rrf={_fmt_ms(tm['rrf_fusion_ms'])} | "
        f"bge={_fmt_ms(tm['bge_reranking_ms'])} | reader={_fmt_ms(tm['xlmr_reader_ms'])} | "
        f"total={_fmt_ms(tm['total_ms'])}"
    )
    print("\nLang |  N |    EM |    F1 |   R@5 |  R@10 |  R@15 |  BGE ms | Total ms")
    print("-----+----+-------+-------+-------+-------+-------+---------+---------")
    for lg, s in summary["by_lang"].items():
        t = s["avg_timings_ms"]
        print(
            f" {lg:2s}  | {s['n']:2d} | {_fmt_pct(s['em'])} | {_fmt_pct(s['f1'])} | "
            f"{_fmt_pct(s['recall_at_5'])} | {_fmt_pct(s['recall_at_10'])} | "
            f"{_fmt_pct(s['recall_at_15'])} | {_fmt_ms(t['bge_reranking_ms'])}  | {_fmt_ms(t['total_ms'])}"
        )


def main():
    parser = argparse.ArgumentParser(description="Evaluate IndicQA Hybrid RAG pipeline.")
    parser.add_argument(
        "--per-lang",
        type=int,
        default=5,
        help="Max held-out test questions per language (0 = all test questions).",
    )
    parser.add_argument(
        "--questions-json",
        type=str,
        default=None,
        help="Optional local JSON file with [{lang, question, answers, gold_pid?}].",
    )
    parser.add_argument(
        "--compare-top-k",
        type=int,
        nargs="+",
        default=[30, 15],
        help="BGE candidate counts to compare on identical test questions.",
    )
    parser.add_argument(
        "--retrieval-mode",
        type=str,
        choices=["hybrid", "dense", "bm25"],
        default="hybrid",
    )
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-lang-filter", action="store_true")
    parser.add_argument("--k-read", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=3.0)
    parser.add_argument("--save-report", type=str, default=None)
    args = parser.parse_args()

    print("Loading IndicQA backend pipeline...")
    rag_app.startup_event()
    if rag_app.state.startup_errors:
        raise RuntimeError(f"Backend startup errors: {rag_app.state.startup_errors}")

    print(
        f"Active config: device={rag_app.DEVICE} | bge_mode={rag_app.state.bge_mode} | "
        f"bge_batch_size={rag_app.BGE_BATCH_SIZE} | bge_max_length={rag_app.BGE_MAX_LENGTH} | "
        f"threads=({torch.get_num_threads()}/{torch.get_num_interop_threads()})"
    )

    if args.questions_json:
        questions = load_questions_from_json(Path(args.questions_json))
    else:
        print(f"Loading held-out IndicQA test split (per_lang={args.per_lang}, seed={SEED})...")
        questions = load_held_out_test_split(per_lang=args.per_lang, seed=SEED)

    print(f"Evaluating {len(questions)} questions across configs: {args.compare_top_k}")
    report = {
        "config": {
            "device": rag_app.DEVICE,
            "bge_mode": rag_app.state.bge_mode,
            "bge_quantize_int8": rag_app.BGE_QUANTIZE_INT8,
            "bge_batch_size": rag_app.BGE_BATCH_SIZE,
            "bge_max_length": rag_app.BGE_MAX_LENGTH,
            "retrieval_top_n": rag_app.RETRIEVAL_TOP_N,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "retrieval_mode": args.retrieval_mode,
            "rerank": not args.no_rerank,
            "language_filter": not args.no_lang_filter,
            "k_read": args.k_read,
            "alpha": args.alpha,
            "num_questions": len(questions),
        },
        "results": {},
    }

    for k in args.compare_top_k:
        records = []
        for idx, item in enumerate(questions, 1):
            rec = run_single_question(
                item,
                bge_top_k=k,
                retrieval_mode=args.retrieval_mode,
                rerank=not args.no_rerank,
                language_filter=not args.no_lang_filter,
                k_read=args.k_read,
                alpha=args.alpha,
            )
            records.append(rec)
            if idx % 10 == 0 or idx == len(questions):
                print(f"  [top_k={k}] completed {idx}/{len(questions)}")
        summary = aggregate_results(records)
        report["results"][f"bge_top_k_{k}"] = summary
        print_summary(f"BGE top_k={k}", summary)

    if len(args.compare_top_k) >= 2:
        k_base, k_new = args.compare_top_k[0], args.compare_top_k[1]
        base = report["results"][f"bge_top_k_{k_base}"]["overall"]
        new = report["results"][f"bge_top_k_{k_new}"]["overall"]
        base_bge = base["avg_timings_ms"]["bge_reranking_ms"] or 0.0
        new_bge = new["avg_timings_ms"]["bge_reranking_ms"] or 0.0
        speedup = (base_bge / new_bge) if new_bge > 0 else float("inf")
        print(f"\n=== Comparison: top_k={k_base} -> top_k={k_new} ===")
        print(f"  EM delta:   {(new['em'] - base['em']) * 100:+.2f} pp")
        print(f"  F1 delta:   {(new['f1'] - base['f1']) * 100:+.2f} pp")
        print(f"  BGE ms:     {base_bge:.1f} -> {new_bge:.1f} ({speedup:.2f}x)")

    if args.save_report:
        out_path = Path(args.save_report)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
