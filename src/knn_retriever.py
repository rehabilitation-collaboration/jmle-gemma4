"""
Phase 3.7 Step 3: kNN Few-shot Retriever

112-118回の過去問をembeddingし、テスト問題に最も類似した過去問を
正答付きでin-context例として返す。

使い方:
    retriever = KNNRetriever()
    examples = retriever.retrieve("問題文...", k=3)
    context = retriever.format_context(examples)
"""

import csv
import json
import numpy as np
from pathlib import Path
from typing import Optional

KNN_DIR = Path(__file__).resolve().parent.parent / "knn"
QUESTIONS_DIR = Path(__file__).resolve().parent.parent / "questions"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

EMBEDDINGS_PATH = KNN_DIR / "question_embeddings.npy"
METADATA_PATH = KNN_DIR / "question_metadata.json"

# Lazy-loaded globals
_model = None
_embeddings = None
_metadata = None


def _load_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("BAAI/bge-m3")
    return _model


def _load_pool():
    global _embeddings, _metadata
    if _embeddings is None:
        _embeddings = np.load(EMBEDDINGS_PATH)
        with open(METADATA_PATH) as f:
            _metadata = json.load(f)
    return _embeddings, _metadata


def build_pool(exam_range: range = range(112, 119)):
    """112-118回の問題をembeddingしてkNNプールを構築する。

    Args:
        exam_range: 含める回の範囲。デフォルトは112-118。
                    119/120は汚染防止のため含めない。
    """
    KNN_DIR.mkdir(parents=True, exist_ok=True)

    # Load all questions and answers
    questions = []
    answers = {}

    for exam in exam_range:
        # Load answers
        csv_path = RESULTS_DIR / f"correct_answers_{exam}.csv"
        if csv_path.exists():
            with open(csv_path) as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    answers[row[0]] = row[1]

        # Load questions (all blocks)
        for block in "ABCDEF":
            q_path = QUESTIONS_DIR / f"{exam}{block}_json.json"
            if not q_path.exists():
                continue
            with open(q_path) as f:
                qs = json.load(f)
            for q in qs:
                qnum = q["number"]
                correct = answers.get(qnum, "")
                questions.append({
                    "number": qnum,
                    "exam": exam,
                    "question": q["question"],
                    "choices": q["choices"],
                    "has_image": q.get("has_image", False),
                    "correct_answer": correct,
                })

    print(f"[kNN] Pool: {len(questions)} questions from exams {list(exam_range)}")

    # Encode with BGE-M3
    model = _load_model()
    texts = [q["question"] for q in questions]
    print(f"[kNN] Encoding {len(texts)} questions with BGE-M3...", flush=True)
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32,
                              show_progress_bar=True)

    # Save
    np.save(EMBEDDINGS_PATH, embeddings)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    print(f"[kNN] Saved: {EMBEDDINGS_PATH} ({embeddings.shape})")
    print(f"[kNN] Saved: {METADATA_PATH} ({len(questions)} entries)")
    return embeddings, questions


class KNNRetriever:
    """kNN few-shot retriever: 類似過去問を正答付きで返す。"""

    def __init__(self):
        self._initialized = False

    def _ensure_loaded(self):
        if self._initialized:
            return
        if not EMBEDDINGS_PATH.exists():
            print("[kNN] Pool not found, building...", flush=True)
            build_pool()
        print("[kNN] Loading kNN pool...", flush=True)
        self.model = _load_model()
        self.embeddings, self.metadata = _load_pool()
        self._initialized = True
        print(f"[kNN] Ready. Pool: {len(self.metadata)} questions, "
              f"Embeddings: {self.embeddings.shape}", flush=True)

    def retrieve(
        self,
        query: str,
        k: int = 3,
        exclude_exam: Optional[int] = None,
        exclude_question: Optional[str] = None,
    ) -> list[dict]:
        """テスト問題に最も類似した過去問をk件返す。

        Args:
            query: テスト問題文
            k: 返す類似問題数
            exclude_exam: 指定回の問題を除外（Leave-one-year-out用）
            exclude_question: 指定問題番号を除外（自分自身除外用）

        Returns:
            list of {number, exam, question, choices, correct_answer, similarity}
        """
        self._ensure_loaded()

        query_emb = self.model.encode([query], normalize_embeddings=True)
        scores = np.dot(self.embeddings, query_emb.T).flatten()

        # Exclude specified exam or question
        for i, meta in enumerate(self.metadata):
            if exclude_exam is not None and meta["exam"] == exclude_exam:
                scores[i] = -1
            if exclude_question is not None and meta["number"] == exclude_question:
                scores[i] = -1

        top_indices = scores.argsort()[-k:][::-1]

        results = []
        for idx in top_indices:
            meta = self.metadata[idx]
            results.append({
                **meta,
                "similarity": float(scores[idx]),
            })
        return results

    def format_context(self, results: list[dict], max_chars: int = 3000) -> str:
        """kNN結果をプロンプト注入用に整形する。"""
        parts = []
        total = 0

        for i, r in enumerate(results):
            # Format: question + choices + correct answer
            choices_str = "\n".join(r["choices"])
            correct = r["correct_answer"]
            text = (
                f"[類似過去問{i+1} (第{r['exam']}回 {r['number']})]"
                f"\n問題：{r['question']}"
                f"\n{choices_str}"
                f"\n正答：{correct}"
            )
            if total + len(text) > max_chars:
                break
            parts.append(text)
            total += len(text)

        return "\n\n".join(parts)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build kNN pool")
    parser.add_argument("--test", type=str, help="Test query")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if args.build:
        build_pool()
    if args.test:
        retriever = KNNRetriever()
        results = retriever.retrieve(args.test, k=args.k)
        for r in results:
            print(f"\n{r['number']} (sim={r['similarity']:.3f})")
            print(f"  Q: {r['question'][:80]}...")
            print(f"  A: {r['correct_answer']}")
