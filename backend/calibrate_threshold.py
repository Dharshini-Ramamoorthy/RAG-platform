"""
Calibrate NO_ANSWER_BGE_THRESHOLD on the held-out IndicQA VALIDATION split.

Important:
- Never uses the test split.
- Reproduces prepare_data.py's exact passage-level split (SEED=42) to isolate `val`.
- Also accepts an optional JSON file of genuinely unanswerable / out-of-corpus queries
  (--unanswerable-json) so false-answer prevention can be evaluated alongside coverage.
- Reports score distributions (min, p5, p10, p25, median, p75, max) and threshold sweep.

Usage (from backend/ with venv active):
  python calibrate_threshold.py --per-lang 5 --save-report val_threshold_report.json
  python calibrate_threshold.py --val-json my_val.json --unanswerable-json ooc.json
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

import app as rag_app

LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "or", "pa", "as"]
SEED = 42


def _clean_answers(ctx: str, texts, starts):
    out = []
    for t, s in zip(texts, starts):
        if not t.strip():
            continue
        if ctx[s : s + len(t)] == t or ctx.find(t) >= 0:
            out.append(t)
    return out


def load_val_split(per_lang: int, seed: int = SEED) -> List[dict]:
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
                nt = _clean_answers(
                    ex["context"],
                    ex["answers"]["text"],
                    ex["answers"]["answer_start"],
                )
                if not nt:
                    continue
                rows.append({"lang": lg, "question": ex["question"], "context": ex["context"]})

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

    corpus_pid = {p: i for i, p in enumerate(rag_app.state.passages)}
    val_df = df[df.split == "val"].copy()

    selected: List[dict] = []
    for lg in LANGS:
        sub = val_df[val_df.lang == lg]
        if per_lang > 0 and len(sub) > per_lang:
            sub = sub.sample(n=per_lang, random_state=seed)
        for _, row in sub.iterrows():
            selected.append(
                {
                    "lang": lg,
                    "question": row["question"],
                    "gold_pid": corpus_pid.get(row["context"]),
                    "answerable": True,
                }
            )
    return selected


def get_top_bge_score(question: str, lang_override: str = "auto") -> dict:
    """Run retrieval + BGE reranking (NO reader) and return top BGE score & gold recall info."""
    state = rag_app.state
    pred_lang = lang_override if lang_override != "auto" else rag_app.predict_language(question)
    allow = state.passage_langs == pred_lang
    if not allow.any():
        allow = np.ones(len(state.passages), dtype=bool)

    topn = rag_app.RETRIEVAL_TOP_N
    q_toks = rag_app.tokenize_bm25(question)
    s_bm25 = np.where(allow, state.bm25.get_scores(q_toks), -1e9)
    idx_bm25 = np.argsort(-s_bm25)[:topn]
    r_bm25 = idx_bm25[allow[idx_bm25]]

    with torch.inference_mode():
        q_emb = state.dense_enc.encode(
            ["query: " + question], normalize_embeddings=True, show_progress_bar=False
        )
    s_dense = np.where(allow, (q_emb @ state.passage_emb.T)[0], -1e9)
    idx_dense = np.argsort(-s_dense)[:topn]
    r_dense = idx_dense[allow[idx_dense]]

    rrf: Dict[int, float] = {}
    for r_list in (r_bm25, r_dense):
        for rank, idx in enumerate(r_list):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)

    cands = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])][:topn]
    rerank_cands = cands[: rag_app.BGE_TOP_K]
    pairs = [(question, state.passages[i]) for i in rerank_cands]

    t0 = time.perf_counter()
    with torch.inference_mode():
        sc = state.reranker.predict(
            pairs, batch_size=rag_app.BGE_BATCH_SIZE, show_progress_bar=False
        )
    bge_ms = (time.perf_counter() - t0) * 1000.0
    sc_arr = np.asarray(sc, dtype=np.float32)
    order = np.argsort(-sc_arr)
    top_pid = rerank_cands[int(order[0])]
    top_score = float(sc_arr[int(order[0])])
    return {
        "pred_lang": pred_lang,
        "top_pid": top_pid,
        "top_bge_score": top_score,
        "bge_ms": round(bge_ms, 2),
        "reranked_pids": [rerank_cands[int(j)] for j in order],
    }


def _percentiles(vals: List[float]) -> dict:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "min": round(float(arr.min()), 5),
        "p5": round(float(np.percentile(arr, 5)), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "median": round(float(np.percentile(arr, 50)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "max": round(float(arr.max()), 5),
    }


def main():
    parser = argparse.ArgumentParser(description="Calibrate NO_ANSWER_BGE_THRESHOLD on val split.")
    parser.add_argument("--per-lang", type=int, default=5)
    parser.add_argument("--val-json", type=str, default=None)
    parser.add_argument("--unanswerable-json", type=str, default=None)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
    )
    parser.add_argument("--save-report", type=str, default=None)
    args = parser.parse_args()

    rag_app.startup_event()
    if rag_app.state.startup_errors:
        raise RuntimeError(f"Startup errors: {rag_app.state.startup_errors}")

    if args.val_json:
        with open(args.val_json, "r", encoding="utf-8") as f:
            val_items = json.load(f)
    else:
        val_items = load_val_split(per_lang=args.per_lang, seed=SEED)

    unans_items: List[dict] = []
    if args.unanswerable_json:
        with open(args.unanswerable_json, "r", encoding="utf-8") as f:
            unans_items = json.load(f)

    ans_records = []
    print(f"Scoring {len(val_items)} answerable validation questions...")
    for idx, item in enumerate(val_items, 1):
        res = get_top_bge_score(item["question"])
        gold_pid = item.get("gold_pid")
        rec = {
            "lang": item.get("lang", "unknown"),
            "top_bge_score": res["top_bge_score"],
            "top_is_gold": (res["top_pid"] == gold_pid) if gold_pid is not None else None,
            "gold_in_reranked": (gold_pid in res["reranked_pids"]) if gold_pid is not None else None,
            "bge_ms": res["bge_ms"],
        }
        ans_records.append(rec)
        print(
            f"  [{idx}/{len(val_items)}] lang={rec['lang']} top_bge={rec['top_bge_score']:.4f} "
            f"top_is_gold={rec['top_is_gold']}"
        )

    unans_records = []
    if unans_items:
        print(f"Scoring {len(unans_items)} unanswerable/out-of-corpus questions...")
        for idx, item in enumerate(unans_items, 1):
            res = get_top_bge_score(item["question"])
            rec = {
                "lang": item.get("lang", "unknown"),
                "top_bge_score": res["top_bge_score"],
                "bge_ms": res["bge_ms"],
            }
            unans_records.append(rec)
            print(f"  [{idx}/{len(unans_items)}] lang={rec['lang']} top_bge={rec['top_bge_score']:.4f}")

    ans_scores = [r["top_bge_score"] for r in ans_records]
    ans_gold_hit_scores = [r["top_bge_score"] for r in ans_records if r["top_is_gold"] is True]
    ans_miss_scores = [r["top_bge_score"] for r in ans_records if r["top_is_gold"] is False]
    unans_scores = [r["top_bge_score"] for r in unans_records]

    print("\n=== Score Distributions ===")
    print("Answerable (all):        ", _percentiles(ans_scores))
    print("Answerable (top==gold):  ", _percentiles(ans_gold_hit_scores))
    print("Answerable (top!=gold):  ", _percentiles(ans_miss_scores))
    if unans_scores:
        print("Unanswerable/OOC:        ", _percentiles(unans_scores))
    else:
        print("Unanswerable/OOC:         (none provided; provide --unanswerable-json)")

    print("\n=== Threshold Sweep ===")
    sweep = []
    for thr in args.thresholds:
        ans_kept = sum(1 for s in ans_scores if s >= thr)
        ans_abstain = len(ans_scores) - ans_kept
        coverage = ans_kept / len(ans_scores) if ans_scores else 0.0
        gold_kept = (
            sum(1 for s in ans_gold_hit_scores if s >= thr) / len(ans_gold_hit_scores)
            if ans_gold_hit_scores
            else None
        )
        ooc_prevented = (
            sum(1 for s in unans_scores if s < thr) / len(unans_scores)
            if unans_scores
            else None
        )
        row = {
            "threshold": thr,
            "answerable_coverage": round(coverage, 4),
            "false_abstentions": ans_abstain,
            "gold_hit_retention": round(gold_kept, 4) if gold_kept is not None else None,
            "ooc_rejection_rate": round(ooc_prevented, 4) if ooc_prevented is not None else None,
        }
        sweep.append(row)
        print(
            f"  thr={thr:.3f} | coverage={coverage*100:5.1f}% | false_abst={ans_abstain:2d} | "
            f"gold_ret={f'{gold_kept*100:5.1f}%' if gold_kept is not None else '  n/a '} | "
            f"ooc_rej={f'{ooc_prevented*100:5.1f}%' if ooc_prevented is not None else '  n/a '}"
        )

    report = {
        "config": {
            "bge_mode": rag_app.state.bge_mode,
            "bge_top_k": rag_app.BGE_TOP_K,
            "bge_max_length": rag_app.BGE_MAX_LENGTH,
            "bge_batch_size": rag_app.BGE_BATCH_SIZE,
            "retrieval_top_n": rag_app.RETRIEVAL_TOP_N,
        },
        "distributions": {
            "answerable_all": _percentiles(ans_scores),
            "answerable_top_is_gold": _percentiles(ans_gold_hit_scores),
            "answerable_top_not_gold": _percentiles(ans_miss_scores),
            "unanswerable_ooc": _percentiles(unans_scores),
        },
        "sweep": sweep,
        "answerable_records": ans_records,
        "unanswerable_records": unans_records,
    }
    if args.save_report:
        with open(args.save_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved calibration report to {args.save_report}")


if __name__ == "__main__":
    main()
