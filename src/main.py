# Changed for the JMLE-Gemma4 study (2026) from IgakuQA119 (https://github.com/naoto-iwase/IgakuQA119),
# Copyright 2025 Naoto Iwase, licensed under the Apache License 2.0 (see LICENSE-IgakuQA119).
import json
import argparse
from src.llm_solver import LLMSolver

def main():
    parser = argparse.ArgumentParser(description="医師国家試験の問題をLLMで解く")
    parser.add_argument(
        "input_json",
        help="入力JSONファイルのパス (例: questions/119A_json.json)"
    )
    parser.add_argument(
        "--model_name",
        required=True,
        help="使用するモデル名 (例: gpt-4o, claude, gemini-2.5-pro)"
    )
    parser.add_argument(
        "--questions",
        nargs="+",
        help="解く問題の番号。指定しない場合は全ての問題を解きます (例: 119A1 119A2)"
    )
    parser.add_argument(
        "--exp",
        default=None,
        help="結果ファイルの識別子。指定しない場合はタイムスタンプが使用されます (例: baseline)"
    )
    parser.add_argument(
        "--supports_vision",
        type=str,
        default=None,
        help="Override vision support setting (true/false). If not provided, uses default from llm_solver."
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Path to a markdown file containing an extended system prompt (principles / few-shot etc.). The content between '## PROMPT BEGIN' and '## PROMPT END' markers is prepended to the default system prompt. Back-compat: omitted = default behavior."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override. Only applied when the model config has no explicit temperature (e.g. ollama-flexible)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed for reproducibility. Passed through to the provider (ollama/OpenAI compatible)."
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=1,
        help="Self-consistency: number of samples per question. >1 enables majority-vote aggregation. Default 1 (no aggregation)."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing answers JSON. Skips already-completed questions."
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Timeout in seconds per question (all samples). If exceeded, skip and continue. Default: no timeout."
    )
    parser.add_argument(
        "--critic_file",
        type=str,
        default=None,
        help="Path to a critic prompt markdown file. Enables 2-step critic: first solve normally, then critique and optionally revise the answer."
    )
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Enable RAG: retrieve relevant context from medical corpus before answering each question."
    )
    parser.add_argument(
        "--rag_top_k",
        type=int,
        default=5,
        help="Number of RAG context chunks to retrieve per question (default: 5)."
    )
    parser.add_argument(
        "--rag_max_chars",
        type=int,
        default=4000,
        help="Maximum total characters for RAG context (default: 4000)."
    )
    parser.add_argument(
        "--rag_alpha",
        type=float,
        default=0.5,
        help="RAG hybrid search alpha: Dense weight (0-1). 1-alpha = BM25 weight. Default: 0.5."
    )

    parser.add_argument(
        "--knn",
        action="store_true",
        help="Enable kNN few-shot: inject similar past exam questions with correct answers."
    )
    parser.add_argument(
        "--knn_k",
        type=int,
        default=3,
        help="Number of similar past questions to inject (default: 3)."
    )
    parser.add_argument(
        "--knn_max_chars",
        type=int,
        default=3000,
        help="Maximum total characters for kNN context (default: 3000)."
    )
    parser.add_argument(
        "--knn_exclude_exam",
        type=int,
        default=None,
        help="Exclude this exam number from kNN pool (for Leave-one-year-out CV)."
    )

    args = parser.parse_args()

    try:
        with open(args.input_json, "r", encoding="utf-8") as f:
            questions = json.load(f)

        if args.questions:
            filtered_questions = [q for q in questions if q["number"] in args.questions]
            if not filtered_questions:
                print(f"指定された問題番号 {args.questions} は見つかりませんでした。")
                return
            questions = filtered_questions

        # RAG retriever setup
        rag_retriever = None
        if args.rag:
            from src.rag_retriever import RAGRetriever
            rag_retriever = RAGRetriever(alpha=args.rag_alpha)
            print(f"[RAG] Enabled: top_k={args.rag_top_k}, max_chars={args.rag_max_chars}, alpha={args.rag_alpha}")

        # kNN few-shot retriever setup
        knn_retriever = None
        if args.knn:
            from src.knn_retriever import KNNRetriever
            knn_retriever = KNNRetriever()
            print(f"[kNN] Enabled: k={args.knn_k}, max_chars={args.knn_max_chars}")

        solver = LLMSolver(
            prompt_file=args.prompt_file,
            sampling_temperature=args.temperature,
            sampling_seed=args.seed,
            n_samples=args.n_samples,
            question_timeout=args.timeout,
            critic_file=args.critic_file,
            rag_retriever=rag_retriever,
            rag_top_k=args.rag_top_k,
            rag_max_chars=args.rag_max_chars,
            knn_retriever=knn_retriever,
            knn_k=args.knn_k,
            knn_max_chars=args.knn_max_chars,
            knn_exclude_exam=args.knn_exclude_exam,
        )

        results = solver.process_questions(
            questions,
            args.model_name,
            file_exp=args.exp,
            supports_vision_override_str=args.supports_vision,
            resume=args.resume,
        )
        
        print("処理が完了しました。")
        print("結果は answers/ ディレクトリに保存されています。")

    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")

if __name__ == "__main__":
    main()