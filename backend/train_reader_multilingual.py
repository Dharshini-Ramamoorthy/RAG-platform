"""
Kaggle GPU training script to upgrade `reader_large_ft` for BOTH:
  1. All 11 Indic languages (IndicQA, repaired offsets, passage-level split)
  2. English QA + robust unanswerable/no-answer detection (SQuAD v2.0)
  3. Hard-negative IndicQA pairs (same-language unrelated passages -> target [0, 0])

Drop this into a Kaggle GPU notebook (T4 x2 / P100) to train a stronger replacement
checkpoint without changing any inference code or slowing down CPU runtime.

Usage on Kaggle:
  !pip install -q transformers datasets accelerate sentencepiece
  !python train_reader_multilingual.py --output-dir /kaggle/working/reader_large_ft_v2
"""

import argparse
import random
from typing import List

import numpy as np
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DefaultDataCollator,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "deepset/xlm-roberta-large-squad2"
INDIC_LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "or", "pa", "as"]
SEED = 42


def _repair_answer(ctx: str, texts, starts):
    for t, s in zip(texts, starts):
        if not t or not t.strip():
            continue
        if ctx[s : s + len(t)] == t:
            return t, int(s)
        pos = ctx.find(t)
        if pos >= 0:
            return t, int(pos)
    return None, -1


def build_training_examples(
    squad_limit: int = 12000,
    indic_neg_ratio: float = 0.25,
    seed: int = SEED,
) -> tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    np.random.seed(seed)

    # 1. IndicQA (all 11 languages, passage-level 80/20 split for train/val)
    indic_rows = []
    by_lang = {lg: [] for lg in INDIC_LANGS}
    for lg in INDIC_LANGS:
        ds = load_dataset(
            "ai4bharat/IndicQA",
            data_files=f"indicqa.{lg}/test/*.parquet",
            revision="refs/convert/parquet",
        )
        for split in ds.keys():
            for ex in ds[split]:
                ans_t, ans_s = _repair_answer(
                    ex["context"], ex["answers"]["text"], ex["answers"]["answer_start"]
                )
                if ans_t is None:
                    continue
                row = {
                    "lang": lg,
                    "question": ex["question"],
                    "context": ex["context"],
                    "answer_text": ans_t,
                    "answer_start": ans_s,
                    "is_impossible": False,
                }
                indic_rows.append(row)
                by_lang[lg].append(ex["context"])

    passages = sorted({r["context"] for r in indic_rows})
    rng.shuffle(passages)
    cut = int(0.8 * len(passages))
    train_p = set(passages[:cut])
    indic_train = [r for r in indic_rows if r["context"] in train_p]
    indic_val = [r for r in indic_rows if r["context"] not in train_p]

    # 2. Hard-negative IndicQA pairs (same language, different passage -> [CLS] no-answer)
    n_neg = int(len(indic_train) * indic_neg_ratio)
    for _ in range(n_neg):
        base = rng.choice(indic_train)
        pool = by_lang[base["lang"]]
        if len(pool) < 2:
            continue
        other_ctx = rng.choice(pool)
        if other_ctx == base["context"]:
            continue
        indic_train.append(
            {
                "lang": base["lang"],
                "question": base["question"],
                "context": other_ctx,
                "answer_text": "",
                "answer_start": -1,
                "is_impossible": True,
            }
        )

    # 3. SQuAD v2.0 (English answerable + unanswerable examples)
    squad = load_dataset("rajpurkar/squad_v2", split="train")
    squad_indices = list(range(len(squad)))
    rng.shuffle(squad_indices)
    squad_train = []
    for i in squad_indices[:squad_limit]:
        ex = squad[i]
        texts = ex["answers"]["text"]
        starts = ex["answers"]["answer_start"]
        if not texts:
            squad_train.append(
                {
                    "lang": "en",
                    "question": ex["question"],
                    "context": ex["context"],
                    "answer_text": "",
                    "answer_start": -1,
                    "is_impossible": True,
                }
            )
        else:
            squad_train.append(
                {
                    "lang": "en",
                    "question": ex["question"],
                    "context": ex["context"],
                    "answer_text": texts[0],
                    "answer_start": int(starts[0]),
                    "is_impossible": False,
                }
            )

    train_all = indic_train + squad_train
    rng.shuffle(train_all)
    print(f"Train examples: {len(train_all)} (IndicQA+neg={len(indic_train)}, SQuAD2={len(squad_train)}) | Val: {len(indic_val)}")
    return train_all, indic_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--output-dir", default="/kaggle/working/reader_large_ft_v2")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--squad-limit", type=int, default=12000)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForQuestionAnswering.from_pretrained(args.base_model)

    train_rows, val_rows = build_training_examples(squad_limit=args.squad_limit)
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    def preprocess(examples):
        tokenized = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=args.max_len,
            stride=args.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        sample_map = tokenized.pop("overflow_to_sample_mapping")
        offsets = tokenized.pop("offset_mapping")
        start_positions, end_positions = [], []

        for i, off in enumerate(offsets):
            sample_idx = sample_map[i]
            if examples["is_impossible"][sample_idx]:
                start_positions.append(0)
                end_positions.append(0)
                continue
            start_char = examples["answer_start"][sample_idx]
            end_char = start_char + len(examples["answer_text"][sample_idx])
            seq_ids = tokenized.sequence_ids(i)

            ctx_start = seq_ids.index(1) if 1 in seq_ids else 0
            ctx_end = len(seq_ids) - 1 - seq_ids[::-1].index(1) if 1 in seq_ids else 0

            if not (off[ctx_start][0] <= start_char and off[ctx_end][1] >= end_char):
                start_positions.append(0)
                end_positions.append(0)
                continue

            tok_s = ctx_start
            while tok_s <= ctx_end and off[tok_s][0] <= start_char:
                tok_s += 1
            start_positions.append(max(ctx_start, tok_s - 1))

            tok_e = ctx_end
            while tok_e >= ctx_start and off[tok_e][1] >= end_char:
                tok_e -= 1
            end_positions.append(min(ctx_end, tok_e + 1))

        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        return tokenized

    tok_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tok_val = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tok_train,
        eval_dataset=tok_val,
        data_collator=DefaultDataCollator(),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved upgraded reader checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
