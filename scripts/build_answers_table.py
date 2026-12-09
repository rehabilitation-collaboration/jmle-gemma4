"""Build the per-question model answer table from the original answer files.

Reads the answer JSON files written by external/IgakuQA119/main.py and writes:
  data/model_answers.csv   one row per question x condition x run. Final answer (answers[0]),
                           the three self-consistency samples (SC3 conditions), confidence, error mark.
                           No question text, choices or model reasoning is copied.
  data/answer_sources.csv  one row per answer file with its sha256, so holders of the original files
                           can confirm that the table came from them, and the model name and the first
                           and last answer time recorded in the file.
  data/prompt_trials.csv   the same record for the answer files of the first and second versions of the
                           prompt, tried on the 119th examination before v3 (not used for any number).

Each input file is named exactly (no glob): several similarly named runs sit in the same folders.
The expected question set of every condition comes from the question files (number and has_image only).
The script stops with a reason on a missing or extra question, a duplicate, a missing file, an answer
file whose shape is not the expected one, or a has_image value that differs from the question file.
Grading (correct or not) is not done here.

Usage: python3 -I scripts/build_answers_table.py <answers dir> <questions dir> [<repo dir>]
  <answers dir>    external/IgakuQA119/answers (not included in this repository)
  <questions dir>  external/IgakuQA119/questions (not included in this repository)
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

YEARS = range(112, 120)
BLOCKS = "ABCDEF"
SC3_CONDITIONS = {"sc3", "sc3_vision"}  # answers[0] = majority vote, answers[1..3] = samples 0..2
NON_PRIMARY_RUNS = {("v3", "quant_test")}  # second run of the 119th v3; the original paper used it
COLUMNS = ["exam", "question_id", "condition", "run", "primary", "answer", "sample_1", "sample_2",
           "sample_3", "confidence", "error", "has_image", "source_file"]
SOURCE_COLUMNS = ["condition", "run", "exam", "block", "source_file", "sha256", "model", "first_answer",
                  "last_answer"]
PROMPT_TRIALS = [("v1", f"119{b}_e4b_v1.json") for b in "BC"] + [("v2", f"119{b}_e4b_v2.json") for b in BLOCKS]
TRIAL_COLUMNS = ["prompt", "source_file", "sha256", "questions", "model", "first_answer", "last_answer"]


def input_groups():
    """(condition, run, exam, {block: path relative to the answers dir})"""
    for y in YEARS:
        yield "raw", "bf16_all_years", y, {b: f"bf16_all_years/{y}{b}_raw_standalone_bf16.json" for b in BLOCKS}
        yield "v3", "bf16_all_years", y, {b: f"bf16_all_years/{y}{b}_v3_standalone_bf16.json" for b in BLOCKS}
        yield "sc3", "sc3_bf16", y, {b: f"sc3_bf16/{y}{b}_v3_sc3_bf16.json" for b in BLOCKS}
    quant = {b: f"quant_test/119{b}_v3_standalone_bf16.json" for b in BLOCKS}
    quant["B"] = "quant_test/119B_v3_standalone_bf16_full.json"
    yield "v3", "quant_test", 119, quant
    for run, suffix in (("aws_run1", "aws"), ("aws_run2", "run2"), ("aws_run3", "run3")):
        yield "q4km_cuda", run, 119, {b: f"{run}/119{b}_v3_standalone_{suffix}.json" for b in BLOCKS}
    yield "q4km_mps", "e4b_v3", 119, {b: f"119{b}_e4b_v3.json" for b in BLOCKS}
    yield "sc3_vision", "sc3_bf16_vision", 119, {b: f"sc3_bf16_vision/119{b}_v3_sc3_bf16_vision.json" for b in BLOCKS}


def fail(msg: str):
    sys.exit(f"FAIL: {msg}")


def load_questions(questions_dir: Path) -> dict:
    """question_id -> (exam, position, has_image), in question-file order"""
    questions = {}
    for y in YEARS:
        for b in BLOCKS:
            for q in json.loads((questions_dir / f"{y}{b}_json.json").read_text(encoding="utf-8")):
                if q["number"] in questions:
                    fail(f"question {q['number']} appears twice in the question files")
                questions[q["number"]] = (y, len(questions), q["has_image"])
    return questions


def expected_ids(questions: dict, condition: str, exam: int) -> set:
    return {qid for qid, (y, _, img) in questions.items()
            if y == exam and (img or condition != "sc3_vision")}


def answer_fields(item: dict, condition: str, where: str) -> dict:
    answers = item["answers"]
    n_expected = 4 if condition in SC3_CONDITIONS else 1
    if answers and len(answers) != n_expected:
        fail(f"{where}: {len(answers)} answers, expected {n_expected}")
    samples = answers[1:]
    if [s.get("sample_index") for s in samples] != list(range(len(samples))):
        fail(f"{where}: samples are not in sample_index order 0..2")
    final = answers[0] if answers else {}
    error = ("no_answers" if not answers else "null_answer" if final.get("answer") is None
             else "empty_answer" if final["answer"] == "" else "")
    sample_answers = [s.get("answer") for s in samples] + [None] * (3 - len(samples))
    return {"answer": final.get("answer"), "confidence": final.get("confidence"), "error": error,
            **{f"sample_{i + 1}": a for i, a in enumerate(sample_answers)}}


def read_group(answers_dir: Path, questions: dict, group) -> tuple:
    condition, run, exam, files = group
    rows, sources = [], []
    for block, rel in files.items():
        path = answers_dir / rel
        if not path.is_file():
            fail(f"missing answer file {rel}")
        raw = path.read_bytes()
        sources.append({"condition": condition, "run": run, "exam": exam, "block": block, "source_file": rel,
                        **file_record(raw)})
        for item in json.loads(raw)["results"]:
            qid = item["question_number"]
            where = f"{rel} {qid}"
            if not qid.startswith(f"{exam}{block}") or qid not in questions:
                fail(f"{where}: question does not belong to exam {exam} block {block}")
            if item["has_image"] != questions[qid][2]:
                fail(f"{where}: has_image differs from the question file")
            rows.append({"exam": exam, "question_id": qid, "condition": condition, "run": run,
                         "primary": (condition, run) not in NON_PRIMARY_RUNS,
                         **answer_fields(item, condition, where),
                         "has_image": item["has_image"], "source_file": rel})
    check_coverage(rows, expected_ids(questions, condition, exam), f"{condition}/{run}/{exam}")
    return rows, sources


def file_record(raw: bytes) -> dict:
    """sha256, the model names and the first and last answer time recorded in an answer file"""
    answers = [a for item in json.loads(raw)["results"] for a in item["answers"]]
    times = sorted(a["timestamp"] for a in answers if a.get("timestamp"))
    return {"sha256": hashlib.sha256(raw).hexdigest(), "model": "|".join(sorted({a.get("model") or "" for a in answers})),
            "first_answer": times[0] if times else "", "last_answer": times[-1] if times else ""}


def check_coverage(rows: list, expected: set, label: str):
    ids = [r["question_id"] for r in rows]
    if not ids:
        fail(f"{label}: no answers")
    duplicates = sorted({q for q in ids if ids.count(q) > 1})
    missing, extra = sorted(expected - set(ids)), sorted(set(ids) - expected)
    if duplicates or missing or extra:
        fail(f"{label}: duplicates {duplicates[:5]} missing {missing[:5]} extra {extra[:5]} "
             f"({len(duplicates)}/{len(missing)}/{len(extra)})")


def cell(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else value


def write_csv(path: Path, columns: list, rows: list):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: cell(r[k]) for k in columns} for r in rows)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    answers_dir, questions_dir = Path(sys.argv[1]), Path(sys.argv[2])
    repo = Path(sys.argv[3]) if len(sys.argv) == 4 else Path(__file__).resolve().parent.parent
    questions = load_questions(questions_dir)
    rows, sources = [], []
    for group in input_groups():
        group_rows, group_sources = read_group(answers_dir, questions, group)
        rows += sorted(group_rows, key=lambda r: questions[r["question_id"]][1])
        sources += group_sources
    write_csv(repo / "data/model_answers.csv", COLUMNS, rows)
    write_csv(repo / "data/answer_sources.csv", SOURCE_COLUMNS, sources)
    trials = []
    for prompt, rel in PROMPT_TRIALS:
        if not (answers_dir / rel).is_file():
            fail(f"missing answer file {rel}")
        raw = (answers_dir / rel).read_bytes()
        trials.append({"prompt": prompt, "source_file": rel, "questions": len(json.loads(raw)["results"]), **file_record(raw)})
    write_csv(repo / "data/prompt_trials.csv", TRIAL_COLUMNS, trials)
    print(f"OK: {len(rows)} answer rows from {len(sources)} files")


if __name__ == "__main__":
    main()
