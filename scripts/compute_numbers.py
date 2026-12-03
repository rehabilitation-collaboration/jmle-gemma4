"""Compute every number of the paper from the three tables in data/, and nothing else.

Inputs   data/scoring_table.csv, data/model_answers.csv, data/official_thresholds.csv (checked by inputs.py)
Outputs  output/numbers.json             name -> value (unrounded; counts are exact)
         output/accuracy.csv             accuracy per exam x series x part (1 decimal)
         output/reference_points.csv     reference points next to the official pass marks (no pass/fail call)
Main result: accuracy over the scored questions, as the model received them (the dataset text, KD14). Reference points apply the official
treatments and points; they are shown next to the official pass marks without judging whether they were met.
Usage: python3 -I scripts/compute_numbers.py [<repo dir>]
"""
import csv
import json
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyses  # noqa: E402
from inputs import (EXAMS, EXTRA_SERIES_119, IMAGE_ONLY_SERIES, MAIN_SERIES, PARTS, InputError,  # noqa: E402
                    load_answers, load_scoring_table, load_thresholds)
from scoring import is_correct  # noqa: E402

STUDY_REQUIRED_PCT = 80
STUDY_GENERAL_PCT = (70, 65)  # the paper used 70; the study plan said 65 (disclosed, D2)
CORRECT_ONLY_PASS_RATIO = Fraction(4, 5)  # MHLW 112th/116th: 80% of the reduced required maximum
MCNEMAR_PAIRS = (("raw", "v3"), ("v3", "sc3"), ("raw", "sc3"), ("raw", "v3_quant_test"), ("v3_quant_test", "sc3"))
WILSON_Z = 1.96
ALPHA = 0.05


def exams_of(name: str) -> tuple:
    return (119,) if name in EXTRA_SERIES_119 else EXAMS


def grade(answers: dict, table: dict) -> dict:
    """series -> {question_id: correct?} for scored (not excluded) questions"""
    return {name: {q: is_correct(a["answer"], table[q]["answer_type"], table[q]["answer_key"])
                   for q, a in rows.items() if table[q]["treatment"] != "excluded"}
            for name, rows in answers.items()}


def part_questions(res: dict, table: dict, exam: int, part: str) -> list:
    return [q for q in res if table[q]["exam"] == exam and part in ("total", table[q]["part"])]


def accuracy(scored: dict, table: dict, out: dict):
    for name, res in scored.items():
        if name == IMAGE_ONLY_SERIES:
            continue
        for exam in exams_of(name):
            for part in PARTS + ("total",):
                qs = part_questions(res, table, exam, part)
                correct = sum(res[q] for q in qs)
                key = f"acc.{name}.{exam}.{part}"
                out[f"{key}.correct"], out[f"{key}.n"], out[f"{key}.pct"] = correct, len(qs), 100 * correct / len(qs)


def reference_points(scored: dict, table: dict, thresholds: dict, out: dict):
    for exam, t in thresholds.items():  # the official passing scores, written next to the reference points
        for part in PARTS:
            out[f"official.{exam}.{part}.pass"], out[f"official.{exam}.{part}.max"] = t[f"{part}_pass"], t[f"{part}_max"]
    for name, res in scored.items():
        if name == IMAGE_ONLY_SERIES:
            continue
        for exam in exams_of(name):
            for part in PARTS:
                qs = part_questions(res, table, exam, part)
                dropped = [q for q in qs if table[q]["treatment"] == "correct_only" and not res[q]]
                maximum = thresholds[exam][f"{part}_max"] - sum(table[q]["points"] for q in dropped)
                pass_mark = CORRECT_ONLY_PASS_RATIO * maximum if dropped else thresholds[exam][f"{part}_pass"]
                points = sum(table[q]["points"] for q in qs if res[q])
                key = f"points.{name}.{exam}.{part}"
                out.update({f"{key}.points": points, f"{key}.max": maximum, f"{key}.pct": 100 * points / maximum,
                            f"{key}.pass_mark": float(pass_mark),
                            f"{key}.gap": float(points - pass_mark), f"{key}.correct_only_dropped": len(dropped)})


def wilson(count: int, n: int) -> tuple:
    p = count / n
    denom = 1 + WILSON_Z ** 2 / n
    center = (p + WILSON_Z ** 2 / (2 * n)) / denom
    margin = WILSON_Z * math.sqrt((p * (1 - p) + WILSON_Z ** 2 / (4 * n)) / n) / denom
    return max(0.0, center - margin) * 100, min(1.0, center + margin) * 100


def study_criterion(out: dict):
    """the study's own criterion on accuracy (not the official pass rule); disclosed, not a pass/fail claim"""
    for general_pct in STUDY_GENERAL_PCT:
        for name in MAIN_SERIES + tuple(s for s in EXTRA_SERIES_119 if s != IMAGE_ONLY_SERIES):
            met = []
            for exam in exams_of(name):
                req, gen = f"acc.{name}.{exam}.required", f"acc.{name}.{exam}.general"
                ok = (out[f"{req}.correct"] * 100 >= STUDY_REQUIRED_PCT * out[f"{req}.n"]
                      and out[f"{gen}.correct"] * 100 >= general_pct * out[f"{gen}.n"])
                key = f"study_criterion.general{general_pct}.{name}.{exam}"
                out[f"{key}.met"] = ok
                out[f"{key}.required_gap_pp"] = out[f"{req}.pct"] - STUDY_REQUIRED_PCT
                out[f"{key}.general_gap_pp"] = out[f"{gen}.pct"] - general_pct
                met += [exam] if ok else []
            if name in MAIN_SERIES:
                key = f"study_criterion.general{general_pct}.{name}"
                out[f"{key}.years_met"], out[f"{key}.years"] = len(met), len(EXAMS)
                out[f"{key}.years_not_met"] = len(EXAMS) - len(met)
                out[f"{key}.years_met_pct"] = 100 * len(met) / len(EXAMS)
                out[f"{key}.wilson_low_pct"], out[f"{key}.wilson_high_pct"] = wilson(len(met), len(EXAMS))
        for before, after in (("raw", "v3"), ("v3", "sc3")):
            key = f"study_criterion.general{general_pct}"
            met = {s: {e for e in EXAMS if out[f"{key}.{s}.{e}.met"]} for s in (before, after)}
            out[f"{key}.{before}_to_{after}.gained"] = len(met[after] - met[before])
            out[f"{key}.{before}_to_{after}.lost"] = len(met[before] - met[after])


def mcnemar(first: dict, second: dict) -> tuple:
    """continuity-corrected McNemar, two-sided, paired by question id; n01 = first wrong and second right"""
    n01 = sum(1 for q in first if not first[q] and second[q])
    n10 = sum(1 for q in first if first[q] and not second[q])
    if n01 + n10 == 0:
        return n01, n10, 0.0, 1.0
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, chi2, math.erfc(math.sqrt(chi2 / 2))


def of_exam(res: dict, table: dict, exam: int) -> dict:
    return {q: v for q, v in res.items() if table[q]["exam"] == exam}


def mcnemar_tests(scored: dict, table: dict, out: dict):
    for a, b in MCNEMAR_PAIRS:
        for exam in sorted(set(exams_of(a)) & set(exams_of(b))):
            n01, n10, chi2, p = mcnemar(of_exam(scored[a], table, exam), of_exam(scored[b], table, exam))
            key = f"mcnemar.{a}_vs_{b}.{exam}"
            out.update({f"{key}.n01": n01, f"{key}.n10": n10, f"{key}.chi2": chi2, f"{key}.p": p})
    out["mcnemar.v3_vs_sc3.exams_below_alpha"] = sum(out[f"mcnemar.v3_vs_sc3.{e}.p"] < ALPHA for e in EXAMS)
    out["mcnemar.bonferroni_alpha"] = ALPHA / len(EXAMS)


def condition_effect(out: dict, base: str, new: str):
    """`new` against `base` per exam (percentage points), from the unrounded accuracies"""
    deltas = {part: [] for part in PARTS + ("total",)}
    for exam in EXAMS:
        for part in deltas:
            d = out[f"acc.{new}.{exam}.{part}.pct"] - out[f"acc.{base}.{exam}.{part}.pct"]
            out[f"{new}_vs_{base}.{exam}.{part}.delta_pp"] = d
            deltas[part].append(d)
    for part, values in deltas.items():
        key = f"{new}_vs_{base}.{part}"
        out[f"{key}.mean_pp"] = statistics.fmean(values)
        out[f"{key}.sd_population_pp"], out[f"{key}.sd_sample_pp"] = statistics.pstdev(values), statistics.stdev(values)
        out[f"{key}.years_improved"] = sum(d > 0 for d in values)
        out[f"{key}.years_not_worse"] = sum(d >= 0 for d in values)
        out[f"{key}.years_worse"] = sum(d < 0 for d in values)


def compute(data_dir: Path) -> dict:
    table = load_scoring_table(data_dir / "scoring_table.csv")
    thresholds = load_thresholds(data_dir / "official_thresholds.csv", table)
    answers = load_answers(data_dir / "model_answers.csv", table)
    scored = grade(answers, table)
    out = {}
    accuracy(scored, table, out)
    reference_points(scored, table, thresholds, out)
    study_criterion(out)
    mcnemar_tests(scored, table, out)
    condition_effect(out, "v3", "sc3")
    condition_effect(out, "raw", "v3")
    analyses.run_all(scored, answers, table, out)
    return out


def round1(value) -> str:
    """one decimal, half up (a Fraction is rounded exactly; a float by its shortest repr)"""
    if isinstance(value, Fraction):
        exact = Decimal(value.numerator) / Decimal(value.denominator)
    else:
        exact = Decimal(repr(value))
    return str(exact.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def write_outputs(out: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "numbers.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    series = [s for s in MAIN_SERIES + EXTRA_SERIES_119 if s != IMAGE_ONLY_SERIES]
    rows = [(exam, s) for exam in EXAMS for s in series if exam in exams_of(s)]
    acc_cols = [f"{p}_{k}" for p in PARTS + ("total",) for k in ("correct", "n", "pct")]
    pts_cols = [f"{p}_{k}" for p in PARTS for k in ("points", "max", "pass_mark", "gap")]
    for name, cols, prefix in (("accuracy.csv", acc_cols, "acc"), ("reference_points.csv", pts_cols, "points")):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["exam", "series"] + cols)
            for exam, s in rows:
                cells = []
                for col in cols:
                    part, k = col.split("_", 1)
                    v = out[f"{prefix}.{s}.{exam}.{part}.{k}"]
                    cells.append(round1(Fraction(out[f"acc.{s}.{exam}.{part}.correct"] * 100,
                                                 out[f"acc.{s}.{exam}.{part}.n"])) if k == "pct"
                                 else v if isinstance(v, int) else round1(v))
                w.writerow([exam, s] + cells)


def main():
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    try:
        out = compute(repo / "data")
    except InputError as e:
        sys.exit(f"FAIL: {e}")
    write_outputs(out, repo / "output")
    print(f"OK: {len(out)} numbers written to {repo / 'output'}")


if __name__ == "__main__":
    main()
