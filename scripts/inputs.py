"""Read and check the three input tables in data/. Any problem raises InputError with the reason.

Checks: no empty table, no duplicate key, known treatment and part values, every scored question has a key,
the official thresholds cover the 8 exams, the reference maximum points of the scoring table equal the
official maximum points, and every series of answers covers exactly the questions of each exam it answers
(sc3_vision: exactly the image questions of the 119th exam). Excluded questions are answered but not scored.
"""
import csv
from pathlib import Path

EXAMS = tuple(range(112, 120))
TREATMENTS = {"normal", "excluded", "multi", "correct_only", "text_differs"}
PARTS = ("required", "general")
MAIN_SERIES = ("raw", "v3", "sc3")
EXTRA_SERIES_119 = ("v3_quant_test", "q4km_cuda_aws_run1", "q4km_cuda_aws_run2", "q4km_cuda_aws_run3",
                    "q4km_mps", "sc3_vision")
IMAGE_ONLY_SERIES = "sc3_vision"


class InputError(Exception):
    pass


def read_rows(path: Path) -> list:
    if not path.is_file():
        raise InputError(f"missing input {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise InputError(f"empty input {path}")
    return rows


def load_scoring_table(path: Path) -> dict:
    table = {}
    for r in read_rows(path):
        qid = r["question_id"]
        if qid in table:
            raise InputError(f"scoring table: duplicate {qid}")
        if r["treatment"] not in TREATMENTS or r["part"] not in PARTS:
            raise InputError(f"scoring table: unknown treatment or part in {qid}")
        if r["treatment"] != "excluded" and not r["answer_key"]:
            raise InputError(f"scoring table: {qid} is scored but has no answer key")
        if r["treatment"] == "correct_only" and r["part"] != "required":
            raise InputError(f"scoring table: {qid} correct_only outside the required part is not handled")
        table[qid] = {**r, "exam": int(r["exam"]), "points": int(r["points"])}
    if {r["exam"] for r in table.values()} != set(EXAMS):
        raise InputError("scoring table: exams are not 112-119")
    return table


def load_thresholds(path: Path, table: dict) -> dict:
    thresholds = {}
    for r in read_rows(path):
        exam = int(r["exam"])
        if exam in thresholds:
            raise InputError(f"official thresholds: duplicate {exam}")
        thresholds[exam] = {k: int(r[k]) for k in ("required_pass", "required_max", "general_pass", "general_max")}
    if set(thresholds) != set(EXAMS):
        raise InputError(f"official thresholds: exams {sorted(thresholds)} are not 112-119")
    for exam in EXAMS:
        for part in PARTS:
            mx = sum(q["points"] for q in table.values()
                     if q["exam"] == exam and q["part"] == part and q["treatment"] != "excluded")
            if mx != thresholds[exam][f"{part}_max"]:
                raise InputError(f"{exam} {part}: maximum {mx} differs from the official {thresholds[exam][f'{part}_max']}")
    return thresholds


def series_name(condition: str, run: str, primary_runs: dict) -> str:
    """raw / v3 / sc3 / q4km_mps / sc3_vision when the condition has one primary run, else condition_run"""
    return condition if primary_runs[condition] == {run} else f"{condition}_{run}"


def load_answers(path: Path, table: dict) -> dict:
    rows = read_rows(path)
    primary_runs = {}
    for r in rows:
        if r["primary"] == "true":
            primary_runs.setdefault(r["condition"], set()).add(r["run"])
    answers = {}
    for r in rows:
        name = series_name(r["condition"], r["run"], primary_runs)
        if r["question_id"] not in table:
            raise InputError(f"answers: {r['question_id']} is not in the scoring table")
        if r["question_id"] in answers.setdefault(name, {}):
            raise InputError(f"answers: duplicate {name} {r['question_id']}")
        answers[name][r["question_id"]] = {
            "answer": r["answer"], "confidence": float(r["confidence"]) if r["confidence"] else None,
            "samples": [r[f"sample_{i}"] for i in (1, 2, 3)], "has_image": r["has_image"] == "true"}
    check_coverage(answers, table)
    return answers


def check_coverage(answers: dict, table: dict):
    expected_series = set(MAIN_SERIES) | set(EXTRA_SERIES_119)
    if set(answers) != expected_series:
        raise InputError(f"answers: series {sorted(answers)} differ from {sorted(expected_series)}")
    for name, rows in answers.items():
        exams = (119,) if name in EXTRA_SERIES_119 else EXAMS
        expected = {q for q, t in table.items() if t["exam"] in exams}
        if name == IMAGE_ONLY_SERIES:
            expected = {q for q in expected if answers["sc3"].get(q, {}).get("has_image")}
        if set(rows) != expected:
            missing, extra = sorted(expected - set(rows)), sorted(set(rows) - expected)
            raise InputError(f"answers: {name} missing {missing[:5]} extra {extra[:5]} ({len(missing)}/{len(extra)})")
    for name, rows in answers.items():
        if any(a["has_image"] != answers["sc3"][q]["has_image"] for q, a in rows.items()):
            raise InputError(f"answers: {name} has_image differs from sc3")
