"""
Phase 3.4: RAG Retriever モジュール。

問題文からHybrid Search（Dense + BM25 + RRF）でコーパスを検索し、
top-kチャンクを返す。

使い方:
    retriever = RAGRetriever()
    context = retriever.retrieve("胃癌のリスク因子は？", top_k=5)
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Optional

RAG_DIR = Path(__file__).resolve().parent.parent / "rag"
CORPUS_PATH = RAG_DIR / "corpus" / "merged_corpus.jsonl"
EMBEDDINGS_PATH = RAG_DIR / "corpus" / "embeddings_bge_m3.npy"
BM25_PATH = RAG_DIR / "index" / "bm25_index.pkl"

# Lazy-loaded globals (heavy imports)
_model = None
_chunks = None
_embeddings = None
_bm25 = None
_tokenizer = None


def _load_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("BAAI/bge-m3")
    return _model


def _load_corpus():
    global _chunks
    if _chunks is None:
        _chunks = []
        with open(CORPUS_PATH) as f:
            for line in f:
                _chunks.append(json.loads(line))
    return _chunks


def _load_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = np.load(EMBEDDINGS_PATH)
    return _embeddings


def _load_bm25():
    global _bm25, _tokenizer
    if _bm25 is None:
        with open(BM25_PATH, "rb") as f:
            data = pickle.load(f)
        _bm25 = data["bm25"]
        from sudachipy import Dictionary as SudachiDict
        _tokenizer = SudachiDict().create()
    return _bm25, _tokenizer


class RAGRetriever:
    """Hybrid Search retriever (Dense + BM25 + RRF)."""

    def __init__(self, alpha: float = 0.5, rrf_k: int = 60):
        """
        Args:
            alpha: Dense search weight (0-1). 1-alpha = BM25 weight.
            rrf_k: RRF constant (default 60).
        """
        self.alpha = alpha
        self.rrf_k = rrf_k

        # Lazy load on first retrieve
        self._initialized = False

    def _ensure_loaded(self):
        if self._initialized:
            return
        print("[RAG] Loading retriever components...", flush=True)
        self.model = _load_model()
        self.chunks = _load_corpus()
        self.embeddings = _load_embeddings()
        self.bm25, self.tokenizer = _load_bm25()
        self._initialized = True
        print(f"[RAG] Ready. Corpus: {len(self.chunks)} chunks, "
              f"Embeddings: {self.embeddings.shape}", flush=True)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        exclude_exam_year: Optional[int] = None,
        exclude_question: Optional[str] = None,
    ) -> list[dict]:
        """
        クエリに関連するチャンクをtop-k件返す。

        Args:
            query: 検索クエリ（問題文など）
            top_k: 返す件数
            exclude_exam_year: 指定年度の過去問を除外（汚染防止）

        Returns:
            list of {text, source, category, score, dense_rank, bm25_rank}
        """
        self._ensure_loaded()

        # Dense search
        query_emb = self.model.encode([query], normalize_embeddings=True)
        dense_scores = np.dot(self.embeddings, query_emb.T).flatten()
        dense_ranking = dense_scores.argsort()[::-1]

        # BM25 search
        query_tokens = [
            m.surface()
            for m in self.tokenizer.tokenize(query)
            if len(m.surface()) > 1
        ]
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_ranking = bm25_scores.argsort()[::-1]

        # RRF fusion
        k = self.rrf_k
        rrf_scores = np.zeros(len(self.chunks))
        for rank, idx in enumerate(dense_ranking):
            rrf_scores[idx] += self.alpha / (k + rank + 1)
        for rank, idx in enumerate(bm25_ranking):
            rrf_scores[idx] += (1 - self.alpha) / (k + rank + 1)

        # Exclude specific exam year or question (contamination prevention)
        if exclude_exam_year is not None:
            for i, chunk in enumerate(self.chunks):
                if chunk.get("exam_year") == exclude_exam_year:
                    rrf_scores[i] = -1
        if exclude_question is not None:
            for i, chunk in enumerate(self.chunks):
                if chunk.get("question_number") == exclude_question:
                    rrf_scores[i] = -1

        # Top-K
        top_indices = rrf_scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            d_rank = int(np.where(dense_ranking == idx)[0][0])
            b_rank = int(np.where(bm25_ranking == idx)[0][0])
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "category": chunk.get("category", ""),
                "article_title": chunk.get("article_title", ""),
                "question_number": chunk.get("question_number", ""),
                "score": float(rrf_scores[idx]),
                "dense_rank": d_rank,
                "bm25_rank": b_rank,
            })

        return results

    def format_context(self, results: list[dict], max_chars: int = 4000) -> str:
        """検索結果をLLMプロンプトに注入する形式に整形する。"""
        context_parts = []
        total_chars = 0

        for i, r in enumerate(results):
            text = r["text"]
            # Truncate long chunks
            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining < 200:
                    break
                text = text[:remaining] + "..."

            context_parts.append(f"[参考資料{i+1}]\n{text}")
            total_chars += len(text)

        return "\n\n".join(context_parts)
