# Changed for the JMLE-Gemma4 study (2026) from IgakuQA119 (https://github.com/naoto-iwase/IgakuQA119),
# Copyright 2025 Naoto Iwase, licensed under the Apache License 2.0 (see LICENSE-IgakuQA119).
import os
import copy
import json
import traceback
import signal
from typing import Dict, List, Optional, Any
import time
import random
import anthropic
from openai import OpenAI
from datetime import datetime
from dotenv import load_dotenv
import textwrap
from tqdm import tqdm
import glob
import base64
from .process_llm_output import OutputProcessor


class QuestionTimeoutError(Exception):
    """Raised when a question exceeds the configured timeout."""
    pass


def _timeout_handler(signum, frame):
    raise QuestionTimeoutError("Question timeout exceeded")

load_dotenv()

class LLMSolver:
    def __init__(self, system_prompt_type="default", prompt_file: Optional[str] = None,
                 sampling_temperature: Optional[float] = None, sampling_seed: Optional[int] = None,
                 n_samples: int = 1, question_timeout: Optional[int] = None,
                 critic_file: Optional[str] = None,
                 rag_retriever=None, rag_top_k: int = 5, rag_max_chars: int = 4000,
                 knn_retriever=None, knn_k: int = 3, knn_max_chars: int = 3000,
                 knn_exclude_exam: Optional[int] = None):
        self.output_processor = OutputProcessor()
        self.sampling_temperature = sampling_temperature
        self.sampling_seed = sampling_seed
        self.n_samples = max(1, int(n_samples))
        self.question_timeout = question_timeout
        self.critic_prompt_template = None
        self.rag_retriever = rag_retriever
        self.rag_top_k = rag_top_k
        self.rag_max_chars = rag_max_chars
        self.knn_retriever = knn_retriever
        self.knn_k = knn_k
        self.knn_max_chars = knn_max_chars
        self.knn_exclude_exam = knn_exclude_exam

        # Load critic prompt if provided
        if critic_file:
            with open(critic_file, "r", encoding="utf-8") as f:
                raw = f.read()
            begin_tag = "<!-- PROMPT BEGIN -->"
            end_tag = "<!-- PROMPT END -->"
            if begin_tag in raw and end_tag in raw:
                self.critic_prompt_template = raw.split(begin_tag, 1)[1].split(end_tag, 1)[0].strip()
            else:
                self.critic_prompt_template = raw.strip()
            print(f"[LLMSolver] Loaded critic prompt from {critic_file} ({len(self.critic_prompt_template)} chars)")

        if system_prompt_type == "default":
            base_prompt = textwrap.dedent("""\
                あなたは医師国家試験問題を解く優秀で論理的なアシスタントです。
                以下のルールを守って、問題文と選択肢（または数値入力の指示）を確認し、回答してください。

                【ルール】
                1. 明示的な指示がない場合は、単一選択肢のみ選ぶ（例: "a", "d"）。
                2. 「2つ選べ」「3つ選べ」などとあれば、その数だけ選択肢をアルファベット順で列挙する（例: "ac", "bd"）。
                3. 選択肢が存在せず数値入力が求められる場合は、指定がない限りそのままの数値を答える（例: answer: 42）。
                4. 画像（has_image=True）は参考情報とし、特別な形式は不要。
                5. 不要な装飾やMarkdown記法は含めず、以下の形式に従って厳密に出力してください：

                answer: [選んだ回答(単数/複数/数値)]
                confidence: [0.0～1.0の確信度]
                explanation: [選択理由や重要な根拠を簡潔に]

                【answerについて注意】
                - 問題は単数選択、複数選択、数値入力のいずれかであり、問題文からその形式を判断する。
                - 「どれか。」で終わる選択問題で数が明記されていない場合は、五者択一を意味するので選択肢を必ず1つだけ選び小文字のアルファベットで回答する。（単数選択）
                - 「2つ選べ」「3つ選べ」などと書いてある場合に限り、指定された数だけの複数選択肢を選び、小文字のアルファベット順（abcde順）に並び替えて列挙する。（複数選択）
                - 選択肢が存在しない場合は、小数や四捨五入など、問題文で特に指示があればそれに従い、選択肢記号ではなく数値を回答する。（数値入力）
                - 問題に関連しない余計な文は書かず、指定のキー(answer, confidence, explanation)を上記の出力に従って厳密に出力する。
            """)
        else:
            raise ValueError("無効なsystem_prompt_typeが指定されました。")

        # Phase 2: 追加プロンプト（原則 / 思考手順 / Few-shot 等）の前置読み込み
        if prompt_file:
            with open(prompt_file, "r", encoding="utf-8") as f:
                raw = f.read()
            begin_tag = "<!-- PROMPT BEGIN -->"
            end_tag = "<!-- PROMPT END -->"
            if begin_tag in raw and end_tag in raw:
                extra = raw.split(begin_tag, 1)[1].split(end_tag, 1)[0].strip()
            else:
                extra = raw.strip()
            self.system_prompt = extra + "\n\n" + base_prompt
            print(f"[LLMSolver] Loaded extended prompt from {prompt_file} ({len(extra)} chars prepended)")
        else:
            self.system_prompt = base_prompt

        self.models: Dict[str, Dict[str, Any]] = {
            "o1": {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "model_name": "o1",
                "client_type": "openai",
                "supports_vision": True,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {}
            },
            "gpt-4o": {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "model_name": "gpt-4o",
                "client_type": "openai",
                "supports_vision": True,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {}
            },
            "o3-mini": {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "model_name": "o3-mini",
                "client_type": "openai",
                "supports_vision": False,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {"reasoning_effort": "high"}
            },
            "claude-3.5-sonnet": {
                "api_key": os.getenv("ANTHROPIC_API_KEY"),
                "model_name": "claude-3-5-sonnet-20241022",
                "client_type": "anthropic",
                "supports_vision": True,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {
                    "temperature": 0.2,
                    "max_tokens": 1000
                }
            },
            "gemma-3": {
                "api_key": os.getenv("GEMINI_API_KEY"),
                "base_url": "https://generativelanguage.googleapis.com/v1beta/",
                "model_name": "gemma-3-27b-it",
                "client_type": "openai",
                "supports_vision": False,
                "system_role": "user",
                "system_prompt": self.system_prompt,
                "parameters": {}
            },
            "gemini-flexible": {
                "api_key": os.getenv("GEMINI_API_KEY"),
                "base_url": "https://generativelanguage.googleapis.com/v1beta/",
                "model_name": None,
                "client_type": "openai",
                "supports_vision": True,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {}
            },
            "openrouter-flexible": {
                "api_key": os.getenv("OPENROUTER_API_KEY"),
                "base_url": "https://openrouter.ai/api/v1",
                "model_name": None,
                "client_type": "openai",
                "supports_vision": False,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {},
                "extra_headers": {
                    "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://yourapp.example"),
                    "X-Title": os.getenv("OPENROUTER_APP_TITLE", "LLMSolver")
                },
                "extra_body": {
                    "enable_thinking": True
                }
            },
            "ollama-flexible": {
                "api_key": "ollama",
                "base_url": "http://localhost:11434/v1",
                "model_name": None,
                "client_type": "openai",
                "supports_vision": False,
                "system_role": "system",
                "system_prompt": self.system_prompt,
                "parameters": {}
            },
            "plamo-flexible": {
                "api_key": os.getenv("PLAMO_API_KEY"),
                "base_url": "https://platform.preferredai.jp/api/completion/v1",
                "model_name": None,
                "client_type": "openai",
                "supports_vision": False,
                "system_role": "user",
                "system_prompt": self.system_prompt,
                "parameters": {}
            }
        }

    def get_config_and_client(self, model_key: str):
        """モデルキーから設定とクライアントを返す。未定義キーは柔軟に解決"""

        if model_key in self.models:
            config = self.models[model_key]
        else:
            if model_key.startswith("gemini-"):
                config = copy.deepcopy(self.models["gemini-flexible"])
                config["model_name"] = model_key
            elif model_key.startswith("hf.co/") or model_key.startswith("huggingface.co/"):
                config = copy.deepcopy(self.models["ollama-flexible"])
                config["model_name"] = model_key
            elif model_key.startswith("ollama-"):
                config = copy.deepcopy(self.models["ollama-flexible"])
                config["model_name"] = model_key.split("ollama-", 1)[1]
            elif model_key.startswith("openrouter-"):
                config = copy.deepcopy(self.models["openrouter-flexible"])
                config["model_name"] = model_key.split("openrouter-", 1)[1]
            elif model_key.startswith("plamo-"):
                config = copy.deepcopy(self.models["plamo-flexible"])
                config["model_name"] = model_key
            else:
                raise ValueError(f"未定義のモデルキーです: {model_key}")

        # Inject sampling overrides (temperature/seed) if provided.
        # Existing temperature settings in config (e.g., Claude 0.2) are preserved — only fill if unset.
        if self.sampling_temperature is not None or self.sampling_seed is not None:
            params = dict(config.get("parameters", {}))
            if self.sampling_temperature is not None and "temperature" not in params:
                params["temperature"] = self.sampling_temperature
            if self.sampling_seed is not None and "seed" not in params:
                params["seed"] = self.sampling_seed
            config = copy.deepcopy(config)
            config["parameters"] = params

        if config["client_type"] == "anthropic":
            client = anthropic.Anthropic(api_key=config["api_key"])
            return config, client
        else:
            client_args = {
                "api_key": config["api_key"]
            }
            if "base_url" in config and config["base_url"]:
                client_args["base_url"] = config["base_url"]
            if config.get("extra_headers"):
                client_args["default_headers"] = config["extra_headers"]

            client = OpenAI(**client_args)
            return config, client

    def solve_question(self, question: Dict, model_key: str, supports_vision_override: Optional[bool] = None,
                       sample_idx: int = 0) -> Dict:
        """1つの問題を解く。sample_idx>0 のとき、seed を sample_idx だけずらす (self-consistency 多様化用)。"""
        config, client = self.get_config_and_client(model_key)

        if supports_vision_override is not None:
            print(f"Overriding supports_vision for {model_key} to {supports_vision_override}")
            config["supports_vision"] = supports_vision_override

        # Self-consistency: vary the per-sample seed by adding sample_idx so each
        # sample gets a distinct (deterministic) seed. Only applies when a base seed
        # is set on the config (e.g., ollama path). For temperature>0 this gives
        # genuine sampling diversity; for temperature=0 it still helps work around
        # the ollama/Metal first-call vs warm-call non-determinism we observed.
        if sample_idx > 0:
            params = config.get("parameters", {})
            if isinstance(params, dict) and "seed" in params:
                config = copy.deepcopy(config)
                config["parameters"] = dict(config["parameters"])
                config["parameters"]["seed"] = int(params["seed"]) + sample_idx

        # RAG: 問題文で検索してコンテキストを注入
        rag_context = ""
        if self.rag_retriever is not None:
            query = question['question']
            qnum = question.get('number', '')
            results = self.rag_retriever.retrieve(
                query, top_k=self.rag_top_k, exclude_question=qnum,
            )
            rag_context = self.rag_retriever.format_context(results, max_chars=self.rag_max_chars)

        # kNN few-shot: 類似過去問を正答付きで注入
        knn_context = ""
        if self.knn_retriever is not None:
            query = question['question']
            qnum = question.get('number', '')
            results = self.knn_retriever.retrieve(
                query, k=self.knn_k,
                exclude_exam=self.knn_exclude_exam,
                exclude_question=qnum,
            )
            knn_context = self.knn_retriever.format_context(results, max_chars=self.knn_max_chars)

        # Build prompt with available contexts
        context_parts = []
        if knn_context:
            context_parts.append(
                "以下は類似した過去の医師国家試験問題と正答です。"
                "知識の参考にしてください。\n\n" + knn_context
            )
        if rag_context:
            context_parts.append(
                "以下の参考資料は補助情報です。回答の参考にしてください。ただし：\n"
                "- 自分の推論に確信がある場合は、参考資料より自分の判断を優先してください。\n"
                "- 計算問題やスコア算出では、参考資料の数値ではなく問題文の数値を使って自分で計算してください。\n"
                "- 参考資料に関連情報がない場合は、自身の知識で回答してください。\n\n"
                + rag_context
            )

        question_part = f"""問題：{question['question']}

選択肢：
{chr(10).join(question['choices'])}

回答を指定された形式で出力してください。"""

        if context_parts:
            prompt = "\n\n---\n\n".join(context_parts) + "\n\n---\n\n" + question_part
        else:
            prompt = question_part

        max_retries = 5
        base_wait_time = 1

        for attempt in range(max_retries):
            try:
                if config["client_type"] == "anthropic":
                    response = client.messages.create(
                        model=config["model_name"],
                        messages=[{"role": "user", "content": prompt}],
                        system=config["system_prompt"],
                        **config["parameters"]
                    )
                    raw_response = response.content[0].text
                    cot = None
                else:
                    messages = [
                        {"role": config["system_role"], "content": config["system_prompt"]},
                        {"role": "user", "content": prompt}
                    ]

                    if config["supports_vision"] and question.get("has_image", False):
                        image_paths = self.get_question_images(question["number"])
                        if not image_paths:
                             print(f"Warning: Question {question['number']} has 'has_image=True' but no image files found.")
                             messages = [
                                {"role": config["system_role"], "content": config["system_prompt"]},
                                {"role": "user", "content": prompt}
                             ]
                        else:
                            content = [{"type": "text", "text": prompt}]
                            for image_path in image_paths:
                                try:
                                    base64_image = self.encode_image(image_path)
                                    content.append({
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{base64_image}"
                                        }
                                    })
                                except FileNotFoundError:
                                    print(f"Warning: Image file not found: {image_path}")
                                    continue

                            if len(content) == 1:
                                print(f"Warning: No valid images found for question {question['number']} despite supports_vision=True and has_image=True.")
                                messages = [
                                    {"role": config["system_role"], "content": config["system_prompt"]},
                                    {"role": "user", "content": prompt}
                                ]
                            else:
                                messages = [
                                    {"role": config["system_role"], "content": config["system_prompt"]},
                                    {"role": "user", "content": content}
                                ]
                    else:
                         messages = [
                            {"role": config["system_role"], "content": config["system_prompt"]},
                            {"role": "user", "content": prompt}
                         ]


                    response = client.chat.completions.create(
                        model=config["model_name"],
                        messages=messages,
                        extra_body=config.get("extra_body", {}),
                        **config["parameters"]
                    )
                    raw_response = response.choices[0].message.content
                    cot = response.choices[0].message.reasoning if hasattr(response.choices[0].message, 'reasoning') else None

                print(f"モデル {model_key} からの応答:")
                if cot:
                    print(f"CoT: {cot}")
                print(f"生の応答: {raw_response}")

                formatted_response, success = self.output_processor.format_model_response(raw_response, cot)

                num_post_attempts = 0
                max_post_attempts = 3
                while not success and num_post_attempts < max_post_attempts:
                    print("ポストプロセスを開始します。")
                    fixed_response = self.perform_postprocessing(raw_response, config, client)
                    formatted_response, success = self.output_processor.format_model_response(fixed_response, cot)
                    num_post_attempts += 1
                    print(f"ポストプロセス試行回数: {num_post_attempts}")
                    if success:
                        print("ポストプロセス成功")
                        print(f"ポストプロセス後の応答: {fixed_response}")
                        raw_response = fixed_response
                    else:
                        raise Exception("ポストプロセスに失敗しました")

                return {
                    "model_used": model_key,
                    "raw_response": raw_response,
                    "answer": formatted_response["answer"],
                    "confidence": formatted_response["confidence"],
                    "explanation": formatted_response["explanation"],
                    "cot": formatted_response["cot"],
                    "timestamp": datetime.now().isoformat()
                }

            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = base_wait_time * (2 ** attempt) + random.uniform(0, 1)
                    print(f"モデル {model_key} でエラー発生: {e}. {wait_time:.2f}秒待機してリトライします ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"モデル {model_key} で最大リトライ回数 ({max_retries}) に達しました。最終エラー: {e}")
                    traceback.print_exc()
                    return {
                        "model_used": model_key,
                        "error": repr(e),
                        "traceback": traceback.format_exc(),
                        "timestamp": datetime.now().isoformat()
                    }

    def solve_with_critic(self, question: Dict, first_answer: Dict, model_key: str) -> Dict:
        """Critic: 1回目の回答を批評して修正する2段階呼び出し。"""
        if not self.critic_prompt_template:
            return first_answer

        config, client = self.get_config_and_client(model_key)

        # Build critic prompt with placeholders filled
        choices_text = chr(10).join(question['choices'])
        critic_prompt = self.critic_prompt_template.replace(
            "{question}", question['question']
        ).replace(
            "{choices}", choices_text
        ).replace(
            "{original_answer}", str(first_answer.get('answer', ''))
        ).replace(
            "{original_confidence}", str(first_answer.get('confidence', ''))
        ).replace(
            "{original_explanation}", str(first_answer.get('explanation', ''))
        )

        # Force temperature=0 for critic (stability)
        critic_config = copy.deepcopy(config)
        critic_config["parameters"] = dict(critic_config.get("parameters", {}))
        critic_config["parameters"]["temperature"] = 0
        if "seed" in critic_config["parameters"]:
            critic_config["parameters"]["seed"] = 99999  # Fixed seed for critic

        max_retries = 3
        base_wait_time = 1

        for attempt in range(max_retries):
            try:
                messages = [
                    {"role": critic_config["system_role"], "content": critic_prompt},
                    {"role": "user", "content": "上記の研修医の回答を批評し、最終回答を出力してください。"}
                ]

                response = client.chat.completions.create(
                    model=critic_config["model_name"],
                    messages=messages,
                    extra_body=critic_config.get("extra_body", {}),
                    **critic_config["parameters"]
                )
                raw_response = response.choices[0].message.content
                cot = response.choices[0].message.reasoning if hasattr(response.choices[0].message, 'reasoning') else None

                print(f"[Critic] 応答: {raw_response[:200]}")

                formatted_response, success = self.output_processor.format_model_response(raw_response, cot)

                if not success:
                    # Try postprocessing
                    fixed = self.perform_postprocessing(raw_response, critic_config, client)
                    formatted_response, success = self.output_processor.format_model_response(fixed, cot)
                    if success:
                        raw_response = fixed

                if success:
                    changed = str(formatted_response["answer"]).strip().lower() != str(first_answer.get("answer", "")).strip().lower()
                    return {
                        "model_used": model_key,
                        "raw_response": raw_response,
                        "answer": formatted_response["answer"],
                        "confidence": formatted_response["confidence"],
                        "explanation": formatted_response["explanation"],
                        "cot": formatted_response["cot"],
                        "timestamp": datetime.now().isoformat(),
                        "critic": {
                            "original_answer": first_answer.get("answer"),
                            "original_confidence": first_answer.get("confidence"),
                            "changed": changed,
                        }
                    }
                else:
                    print(f"[Critic] フォーマット失敗、1回目の回答を維持")
                    return first_answer

            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = base_wait_time * (2 ** attempt) + random.uniform(0, 1)
                    print(f"[Critic] エラー: {e}. {wait_time:.2f}秒後リトライ ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"[Critic] 最大リトライ到達、1回目の回答を維持: {e}")
                    return first_answer

    def _aggregate_samples(self, samples: List[Dict]) -> Dict:
        """Self-consistency aggregation across multiple samples for the same question.

        Strategy: majority vote on the (normalized) `answer` field. Ties broken by
        the highest mean confidence among candidates. The aggregated entry mimics
        the shape returned by ``solve_question`` so downstream tooling (output
        formatter, grader) treats it as a normal answer record.
        """
        from collections import defaultdict

        def norm(a):
            if a is None:
                return ""
            s = str(a).strip().lower()
            s = s.replace("[", "").replace("]", "").replace(",", "").replace(" ", "")
            return "".join(sorted(s))

        # Filter out error samples for voting; if all errors, return the first.
        valid = [s for s in samples if isinstance(s, dict) and "error" not in s and s.get("answer") is not None]
        if not valid:
            base = samples[0] if samples else {}
            return {
                "model_used": base.get("model_used", "Unknown"),
                "answer": None,
                "confidence": 0.0,
                "explanation": "All samples failed.",
                "cot": None,
                "timestamp": datetime.now().isoformat(),
                "aggregation": {
                    "method": "majority_vote",
                    "n_samples": len(samples),
                    "n_valid": 0,
                    "votes": {},
                    "winner_count": 0,
                    "agreement": 0.0,
                },
            }

        # Tally votes by normalized answer.
        buckets: Dict[str, List[Dict]] = defaultdict(list)
        for s in valid:
            buckets[norm(s["answer"])].append(s)

        # Sort candidates by (count desc, mean confidence desc).
        def mean_conf(items):
            cs = [float(x.get("confidence") or 0.0) for x in items]
            return sum(cs) / len(cs) if cs else 0.0

        ranked = sorted(
            buckets.items(),
            key=lambda kv: (len(kv[1]), mean_conf(kv[1])),
            reverse=True,
        )
        winner_key, winner_items = ranked[0]
        # Pick the representative sample = highest individual confidence in the winning bucket.
        rep = max(winner_items, key=lambda x: float(x.get("confidence") or 0.0))

        votes_summary = {k: len(v) for k, v in buckets.items()}
        agreement = len(winner_items) / len(valid)

        return {
            "model_used": rep.get("model_used", "Unknown"),
            "answer": rep.get("answer"),
            "confidence": mean_conf(winner_items),
            "explanation": rep.get("explanation"),
            "cot": rep.get("cot"),
            "raw_response": rep.get("raw_response"),
            "timestamp": datetime.now().isoformat(),
            "aggregation": {
                "method": "majority_vote",
                "n_samples": len(samples),
                "n_valid": len(valid),
                "votes": votes_summary,
                "winner_count": len(winner_items),
                "agreement": agreement,
            },
        }

    def _load_completed_questions(self, file_exp: str) -> tuple:
        """Load already-completed questions from an existing answers JSON.
        Returns (completed_numbers: set, raw_results: list).
        raw_results contains the original internal format for re-saving."""
        output_file = os.path.join("./answers", f"{os.path.basename(file_exp)}.json")
        if not os.path.exists(output_file):
            return set(), []
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            completed = set()
            for r in data.get("results", []):
                qnum = r.get("question_number")
                if qnum:
                    completed.add(qnum)
            print(f"[Resume] {output_file} から {len(completed)} 問の完了データを読み込みました")
            return completed, data.get("results", [])
        except Exception as e:
            print(f"[Resume] 既存ファイルの読み込みに失敗: {e}")
            return set(), []

    def process_questions(self, questions: List[Dict], model_name: str, file_exp: Optional[str] = None,
                          supports_vision_override_str: Optional[str] = None, resume: bool = False) -> List[Dict]:
        """全ての問題を処理"""
        results = []
        if file_exp is None:
            file_exp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Resume: load completed questions and skip them
        completed_numbers = set()
        if resume:
            completed_numbers, _ = self._load_completed_questions(file_exp)

        supports_vision_override: Optional[bool] = None
        if supports_vision_override_str is not None:
            if supports_vision_override_str.lower() == 'true':
                supports_vision_override = True
            elif supports_vision_override_str.lower() == 'false':
                supports_vision_override = False
            else:
                print(f"Warning: Invalid value for --supports_vision '{supports_vision_override_str}'. Expected 'true' or 'false'. Ignoring override.")

        skipped = 0
        timed_out = 0
        for question in tqdm(questions, desc="ブロックを処理中"):
            qnum = question['number']

            # Skip already-completed questions in resume mode
            if qnum in completed_numbers:
                skipped += 1
                continue

            print(f"問題 {qnum} を解答中 (n_samples={self.n_samples})")
            question_result = {
                "question": question,
                "answers": []
            }

            # Timeout guard per question (all samples)
            try:
                if self.question_timeout:
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(self.question_timeout)

                for sample_idx in range(self.n_samples):
                    if self.n_samples > 1:
                        print(f"  サンプル {sample_idx + 1}/{self.n_samples}")
                    answer = self.solve_question(
                        question, model_name,
                        supports_vision_override=supports_vision_override,
                        sample_idx=sample_idx,
                    )
                    if isinstance(answer, dict):
                        answer["sample_index"] = sample_idx
                    question_result["answers"].append(answer)

                if self.question_timeout:
                    signal.alarm(0)  # Cancel alarm

            except QuestionTimeoutError:
                timed_out += 1
                print(f"⚠️ 問題 {qnum} がタイムアウト ({self.question_timeout}秒)。スキップします。")
                signal.alarm(0)
                continue

            # Self-consistency: aggregate via majority vote when n_samples > 1
            if self.n_samples > 1:
                aggregated = self._aggregate_samples(question_result["answers"])
                question_result["aggregated"] = aggregated
                question_result["answers"].insert(0, aggregated)

            # Critic step: apply to the best answer (aggregated for sc5, sole answer for det)
            if self.critic_prompt_template:
                best_answer = question_result["answers"][0]
                if isinstance(best_answer, dict) and "error" not in best_answer:
                    print(f"[Critic] 問題 {qnum} を批評中...")
                    critic_answer = self.solve_with_critic(question, best_answer, model_name)
                    critic_answer["sample_index"] = -1  # Mark as critic
                    question_result["critic_answer"] = critic_answer
                    # Replace the primary answer with critic's answer
                    question_result["answers"].insert(0, critic_answer)

            results.append(question_result)

            try:
                self.output_processor.process_outputs(results, file_exp, merge_existing=resume)
            except Exception as e:
                print(f"結果の保存中にエラーが発生: {str(e)}")

        if skipped:
            print(f"[Resume] {skipped} 問をスキップしました（既に完了済み）")
        if timed_out:
            print(f"[Timeout] {timed_out} 問がタイムアウトしました")

        return results

    def get_question_images(self, question_number):
        """問題番号に関連する画像を取得"""
        image_paths = []
        base_patterns = [
            f"images/{question_number}.jpg",
            f"images/{question_number}.png",
            f"images/{question_number}-*.jpg",
            f"images/{question_number}-*.png",
        ]

        for pattern in base_patterns:
            image_paths.extend(glob.glob(pattern))

        return sorted(image_paths)

    def encode_image(self, image_path):
        """画像をbase64エンコード"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def perform_postprocessing(self, raw_response: str, config: Dict[str, Any], client) -> str:
        """
        モデルに対してシステムプロンプトを再提示し、
        応答を指定フォーマットに従って再整形させる（ポストプロセス）。

        :param raw_response: モデルの初回の未整形応答
        :param config: モデル設定やシステムプロンプトを含む辞書
        :param client: APIを呼び出すためのクライアントインスタンス
        :return: モデルが再整形したテキスト応答（fixed_response）
        """
        system_role = config["system_role"]
        system_prompt = config["system_prompt"]

        retry_prompt = f"""
    以下の「整形前の応答」を、「整形方法の指示」にて指定された形式に厳密に整形してください。
    【整形前の応答】
    {raw_response}

    【整形方法の指示】
    {system_prompt}
    """

        messages = [
            {"role": system_role, "content": system_prompt},
            {"role": "user", "content": retry_prompt}
        ]

        max_retries = 3
        base_wait_time = 1

        for attempt in range(max_retries):
            try:
                if config["client_type"] == "anthropic":
                     response = client.messages.create(
                        model=config["model_name"],
                        messages=[{"role": "user", "content": retry_prompt}],
                        system=config["system_prompt"],
                        **config["parameters"]
                    )
                     fixed_response = response.content[0].text
                else:
                    response = client.chat.completions.create(
                        model=config["model_name"],
                        messages=messages,
                        extra_body=config.get("extra_body", {}),
                        **config["parameters"]
                    )
                    fixed_response = response.choices[0].message.content

                return fixed_response

            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = base_wait_time * (2 ** attempt) + random.uniform(0, 1)
                    print(f"ポストプロセス中にAPIエラー発生: {e}. {wait_time:.2f}秒待機してリトライします ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"ポストプロセス中のAPI呼び出しで最大リトライ回数 ({max_retries}) に達しました。最終エラー: {e}")
                    return ""