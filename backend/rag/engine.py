"""Shared RAG engine singleton preserving the exact IndicQA pipeline & CPU optimizations.

Loads heavy models once during startup, guards concurrent CPU inference with a semaphore,
and supports both the built-in read-only IndicQA corpus and user-uploaded knowledge bases.
"""

import gc
import json
import logging
import pickle
import threading
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from core import config

logger = logging.getLogger("indicqa.rag")


def tokenize_bm25(s: str) -> List[str]:
    """Unicode-aware tokenizer preserving Indic combining marks (matras, virama, nukta)."""
    if not s:
        return []
    text = unicodedata.normalize("NFC", s.lower())
    tokens: List[str] = []
    buf: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N") or ch in ("\u200c", "\u200d"):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def script_id_fallback(s: str) -> str:
    for ch in s:
        if ch.isalpha():
            try:
                name = unicodedata.name(ch).split()[0]
                mapping = {
                    "DEVANAGARI": "hi",
                    "BENGALI": "bn",
                    "TAMIL": "ta",
                    "TELUGU": "te",
                    "GUJARATI": "gu",
                    "KANNADA": "kn",
                    "MALAYALAM": "ml",
                    "ORIYA": "or",
                    "GURMUKHI": "pa",
                }
                if name in mapping:
                    return mapping[name]
            except ValueError:
                continue
    return "en" if any("a" <= c.lower() <= "z" for c in s) else "hi"


class RAGEngine:
    def __init__(self) -> None:
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = None
        self.reader = None
        self.dense_enc = None
        self.reranker = None
        self.bm25: Optional[BM25Okapi] = None
        self.passages: List[str] = []
        self.passage_langs: Optional[np.ndarray] = None
        self.passage_emb: Optional[np.ndarray] = None
        self.lang_vec = None
        self.lang_clf = None
        self.bge_mode: str = "unloaded"
        self.startup_errors: List[str] = []
        self._band_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self._infer_sem = threading.Semaphore(config.INFERENCE_MAX_CONCURRENCY)
        self._kb_index_cache: Dict[int, dict] = {}
        self.loaded: bool = False

    def configure_torch_threads(self) -> None:
        if self.device != "cpu":
            return
        try:
            torch.set_num_threads(config.TORCH_NUM_THREADS)
        except Exception as exc:
            logger.warning("Could not set torch intra-op threads: %s", exc)
        try:
            torch.set_num_interop_threads(config.TORCH_NUM_INTEROP_THREADS)
        except RuntimeError:
            pass
        logger.info(
            "PyTorch CPU threads active: intra_op=%d, inter_op=%d",
            torch.get_num_threads(),
            torch.get_num_interop_threads(),
        )

    def load_models(self) -> None:
        if self.loaded:
            return
        self.startup_errors = []
        self.configure_torch_threads()

        if config.SKIP_MODEL_LOAD:
            self.bge_mode = "skipped_test_mode"
            self.loaded = True
            return

        if not (config.READER_DIR / "config.json").exists():
            self.startup_errors.append(
                f"Fine-tuned reader checkpoint not found at {config.READER_DIR}."
            )
        else:
            self.tok = AutoTokenizer.from_pretrained(str(config.READER_DIR))
            self.reader = (
                AutoModelForQuestionAnswering.from_pretrained(str(config.READER_DIR))
                .to(self.device)
                .eval()
            )

        corpus_path = config.DATA_DIR / "corpus.json"
        emb_path = config.DATA_DIR / "passage_emb.npy"
        clf_path = config.DATA_DIR / "lang_clf.pkl"

        if not corpus_path.exists() or not emb_path.exists():
            self.startup_errors.append(
                f"Prepared IndicQA corpus not found in {config.DATA_DIR}. Run 'python prepare_data.py' first."
            )
            self.loaded = True
            return

        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus_data = json.load(f)
        self.passages = corpus_data["passages"]
        self.passage_langs = np.array(corpus_data["langs"])
        self.passage_emb = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
        self.bm25 = BM25Okapi([tokenize_bm25(p) for p in self.passages])

        if clf_path.exists():
            with open(clf_path, "rb") as f:
                clf_data = pickle.load(f)
            self.lang_vec = clf_data["vec"]
            self.lang_clf = clf_data["clf"]

        self.dense_enc = SentenceTransformer("intfloat/multilingual-e5-base", device=self.device)
        rerank_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            max_length=config.BGE_MAX_LENGTH,
            device=self.device,
            model_kwargs=rerank_kwargs,
        )
        if self.device == "cuda":
            self.bge_mode = "fp16_cuda"
        elif config.BGE_QUANTIZE_INT8:
            try:
                self.reranker.model.eval()
                torch.ao.quantization.quantize_dynamic(
                    self.reranker.model,
                    {torch.nn.Linear},
                    dtype=torch.qint8,
                    inplace=True,
                )
                gc.collect()
                self.bge_mode = "int8_dynamic_cpu"
                logger.info("BGE reranker active mode: int8_dynamic_cpu")
            except Exception as exc:
                logger.warning("INT8 quantization failed (%s); falling back to FP32.", exc)
                del self.reranker
                gc.collect()
                self.reranker = CrossEncoder(
                    "BAAI/bge-reranker-v2-m3",
                    max_length=config.BGE_MAX_LENGTH,
                    device=self.device,
                    model_kwargs={},
                )
                self.bge_mode = "fp32_cpu"
        else:
            self.bge_mode = "fp32_cpu"

        self.loaded = True

    def predict_language(self, text: str) -> str:
        t_norm = unicodedata.normalize("NFC", text or "")
        # Quick Latin-only check so English questions are not forced into an Indic label
        alpha_chars = [c for c in t_norm if c.isalpha()]
        if alpha_chars:
            latin_ratio = sum(1 for c in alpha_chars if c.isascii()) / len(alpha_chars)
            if latin_ratio > 0.85:
                return "en"
        if self.lang_vec is not None and self.lang_clf is not None:
            return str(self.lang_clf.predict(self.lang_vec.transform([t_norm]))[0])
        return script_id_fallback(t_norm)

    def encode_texts(self, texts: List[str], prefix: str = "passage: ") -> np.ndarray:
        """Encode texts using the loaded multilingual-e5-base model with bounded batch size."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        if self.dense_enc is None:
            raise RuntimeError("Dense embedding model is not loaded.")
        prefixed = [prefix + t for t in texts]
        with self._infer_sem:
            with torch.inference_mode():
                emb = self.dense_enc.encode(
                    prefixed,
                    batch_size=config.EMBED_BATCH_SIZE,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        return np.ascontiguousarray(emb, dtype=np.float32)

    def rerank_pairs(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        if self.reranker is None:
            return np.zeros((len(pairs),), dtype=np.float32)
        with self._infer_sem:
            with torch.inference_mode():
                sc = self.reranker.predict(
                    pairs,
                    batch_size=config.BGE_BATCH_SIZE,
                    show_progress_bar=False,
                )
        return np.asarray(sc, dtype=np.float32)

    def _get_span_band(self, max_len: int, max_ans: int) -> torch.Tensor:
        key = (max_len, max_ans, self.device)
        band = self._band_cache.get(key)
        if band is None:
            idx = torch.arange(max_len, device=self.device)
            band = (idx[None, :] >= idx[:, None]) & (idx[None, :] - idx[:, None] < max_ans)
            self._band_cache[key] = band
        return band

    @torch.inference_mode()
    def read_passage_detailed(
        self, question: str, passage: str, max_len: int = 384, stride: int = 128, max_ans: int = 30
    ) -> dict:
        if self.reader is None or self.tok is None:
            raise RuntimeError("Reader model is not loaded.")
        with self._infer_sem:
            batch = self.tok(
                [question],
                [passage],
                truncation="only_second",
                max_length=max_len,
                stride=stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding="max_length",
                return_tensors="pt",
            )
            offs = batch["offset_mapping"]
            ids = batch["input_ids"]
            att = batch["attention_mask"]
            seqm = torch.tensor(
                [[1 if x == 1 else 0 for x in batch.sequence_ids(b)] for b in range(len(ids))],
                dtype=torch.bool,
            )
            band = self._get_span_band(max_len, max_ans)

            best_score, best_span = -1.0, ""
            best_span_logit, best_null_logit, best_null_prob = -1e4, 0.0, 0.0
            for i in range(len(ids)):
                with torch.autocast("cuda", dtype=torch.float16, enabled=(self.device == "cuda")):
                    out = self.reader(
                        input_ids=ids[i : i + 1].to(self.device),
                        attention_mask=att[i : i + 1].to(self.device),
                    )
                sl_raw = out.start_logits[0].float()
                el_raw = out.end_logits[0].float()
                m = seqm[i].to(self.device)
                att_m = att[i].to(self.device).bool()

                sl = sl_raw.masked_fill(~m, -1e4).softmax(-1)
                el = el_raw.masked_fill(~m, -1e4).softmax(-1)
                sc = (sl[:, None] * el[None, :]).masked_fill(~band, 0)
                val, flat = sc.view(-1).max(-1)
                score = float(val.item())

                if score > best_score:
                    f_idx = int(flat.item())
                    si, ei = f_idx // max_len, f_idx % max_len
                    a = int(offs[i][si][0].item())
                    b = int(offs[i][ei][1].item())
                    if b > a:
                        best_score = score
                        best_span = passage[a:b]
                        best_span_logit = float((sl_raw[si] + el_raw[ei]).item())
                        best_null_logit = float((sl_raw[0] + el_raw[0]).item())
                        sl_all = sl_raw.masked_fill(~att_m, -1e4).softmax(-1)
                        el_all = el_raw.masked_fill(~att_m, -1e4).softmax(-1)
                        best_null_prob = float((sl_all[0] * el_all[0]).item())

        return {
            "reader_score": max(best_score, 0.0),
            "answer_span": best_span,
            "span_logit": best_span_logit if best_span else None,
            "null_logit": best_null_logit if best_span else None,
            "null_diff": (best_null_logit - best_span_logit) if best_span else None,
            "null_prob": best_null_prob if best_span else None,
        }

    def evaluate_answerability(
        self,
        span: str,
        reader_score: float,
        span_logit: Optional[float],
        null_diff: Optional[float],
        bge_score: Optional[float] = None,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        if not span or not span.strip():
            return False, "empty_span", "No answer span could be extracted from the provided passages."
        if reader_score <= 0.0:
            return False, "zero_reader_score", "Reader confidence is zero; passages do not appear to answer the question."
        if (
            config.NO_ANSWER_NULL_DIFF_THRESHOLD is not None
            and null_diff is not None
            and null_diff > config.NO_ANSWER_NULL_DIFF_THRESHOLD
        ):
            return (
                False,
                "reader_null_preferred",
                f"Reader favored no-answer (null_diff={null_diff:.2f} > {config.NO_ANSWER_NULL_DIFF_THRESHOLD:.2f}).",
            )
        if (
            config.NO_ANSWER_READER_LOGIT_THRESHOLD is not None
            and span_logit is not None
            and span_logit < config.NO_ANSWER_READER_LOGIT_THRESHOLD
        ):
            return (
                False,
                "reader_logit_below_threshold",
                f"Reader raw span logit ({span_logit:.2f}) is below threshold ({config.NO_ANSWER_READER_LOGIT_THRESHOLD:.2f}).",
            )
        if (
            config.NO_ANSWER_BGE_THRESHOLD is not None
            and bge_score is not None
            and bge_score < config.NO_ANSWER_BGE_THRESHOLD
        ):
            return (
                False,
                "bge_below_threshold",
                f"Top BGE score ({bge_score:.4f}) is below threshold ({config.NO_ANSWER_BGE_THRESHOLD:.4f}).",
            )
        if (
            config.NO_ANSWER_READER_THRESHOLD is not None
            and reader_score < config.NO_ANSWER_READER_THRESHOLD
        ):
            return (
                False,
                "reader_score_below_threshold",
                f"Reader score ({reader_score:.4f}) is below threshold ({config.NO_ANSWER_READER_THRESHOLD:.4f}).",
            )
        return True, None, None

    def invalidate_kb_cache(self, kb_id: int) -> None:
        self._kb_index_cache.pop(kb_id, None)


rag_engine = RAGEngine()
