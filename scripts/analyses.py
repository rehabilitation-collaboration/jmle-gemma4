"""Numbers in the paper's text beyond the main tables: v3 -> SC3 flips, the 118th required part, SC3 three-way
splits, image questions, the image-input pilot, the old/new exam comparison and the precision comparison.
Called by compute_numbers.py with the graded answers; each function adds name -> value pairs to `out`.
"""
import statistics

from inputs import EXAMS, MAIN_SERIES, PARTS, InputError
from scoring import choice_form

HIGH_CONFIDENCE = 0.9  # the paper's split of the model's self-reported confidence
OLD_EXAMS, NEW_EXAMS = tuple(range(112, 117)), tuple(range(117, 120))  # paper: 2018-2022 vs 2023-2025
CUDA_RUNS = ("q4km_cuda_aws_run1", "q4km_cuda_aws_run2", "q4km_cuda_aws_run3")
BLOCKS = "ABCDEF"


def flip_lists(scored: dict, table: dict, exam: int) -> tuple:
    """(v3 wrong -> SC3 right, v3 right -> SC3 wrong) for one exam"""
    v3, sc3 = scored["v3"], scored["sc3"]
    qs = [q for q in v3 if table[q]["exam"] == exam]
    return [q for q in qs if not v3[q] and sc3[q]], [q for q in qs if v3[q] and not sc3[q]]


def flips(scored: dict, answers: dict, table: dict, out: dict):
    totals = {("all", kind): 0 for kind in ("corrected", "lost")}
    totals.update({(band, kind): 0 for band in ("high_conf", "low_conf") for kind in ("corrected", "lost")})
    for exam in EXAMS:
        corrected, lost = flip_lists(scored, table, exam)
        key = f"flips.{exam}"
        out.update({f"{key}.corrected": len(corrected), f"{key}.lost": len(lost),
                    f"{key}.net": len(corrected) - len(lost),
                    f"{key}.ratio": len(corrected) / len(lost) if lost else None})
        for kind, qs in (("corrected", corrected), ("lost", lost)):
            for b in BLOCKS:
                out[f"{key}.block.{b}.{kind}"] = sum(q[3] == b for q in qs)
            confidences = [answers["v3"][q]["confidence"] for q in qs]
            out[f"{key}.{kind}_mean_v3_confidence"] = statistics.fmean(confidences) if qs else None
            totals[("all", kind)] += len(qs)
            for c in confidences:
                totals[("high_conf" if c >= HIGH_CONFIDENCE else "low_conf", kind)] += 1
    for (band, kind), n in totals.items():
        out[f"flips.all_exams.{band}.{kind}"] = n
    for band in ("all", "high_conf", "low_conf"):
        c, lo = totals[(band, "corrected")], totals[(band, "lost")]
        out[f"flips.all_exams.{band}.net"] = c - lo
        out[f"flips.all_exams.{band}.flips"] = c + lo
        out[f"flips.all_exams.{band}.correction_rate"] = c / (c + lo) if c + lo else None


def required_wrong(scored: dict, answers: dict, table: dict, out: dict):
    """SC3 wrong answers in the required part, and how many were also wrong under raw and v3"""
    for exam in EXAMS:
        qs = [q for q in scored["sc3"] if table[q]["exam"] == exam and table[q]["part"] == "required"]
        wrong = [q for q in qs if not scored["sc3"][q]]
        key = f"sc3_required_wrong.{exam}"
        out.update({f"{key}.count": len(wrong), f"{key}.n": len(qs),
                    f"{key}.wrong_in_all_three": sum(not scored["raw"][q] and not scored["v3"][q] for q in wrong),
                    f"{key}.high_conf": sum(answers["sc3"][q]["confidence"] >= HIGH_CONFIDENCE for q in wrong)})


def three_way_splits(answers: dict, out: dict):
    """SC3 questions whose three samples are all different after the vote's normalisation"""
    rows = answers["sc3"].values()
    out["sc3.three_way_splits"] = sum(len({choice_form(s) for s in a["samples"]}) == 3 for a in rows)
    out["sc3.questions"] = len(rows)
    counts = {sum(bool(s) for s in a["samples"]) for a in rows}
    if len(counts) != 1:
        raise InputError(f"answers: sc3 rows have different numbers of samples {sorted(counts)}")
    out["sc3.samples_per_question"] = counts.pop()


def images(answers: dict, table: dict, out: dict):
    for exam in EXAMS:
        qs = [q for q in answers["raw"] if table[q]["exam"] == exam]
        out[f"images.{exam}.count"], out[f"images.{exam}.n"] = sum(answers["raw"][q]["has_image"] for q in qs), len(qs)
    out["images.all_exams.count"] = sum(a["has_image"] for a in answers["raw"].values())
    out["images.all_exams.n"] = len(answers["raw"])


def vision(scored: dict, table: dict, out: dict):
    """119th image questions: SC3 text only vs SC3 with the image, and the combined scores"""
    text, image = scored["sc3"], scored["sc3_vision"]
    out["vision.119.n"] = len(image)
    out["vision.119.text_correct"] = sum(text[q] for q in image)
    out["vision.119.vision_correct"] = sum(image.values())
    out["vision.119.improved"] = sum(not text[q] and image[q] for q in image)
    out["vision.119.worsened"] = sum(text[q] and not image[q] for q in image)
    for b in BLOCKS:
        qs = [q for q in image if q[3] == b]
        key = f"vision.119.block.{b}"
        out[f"{key}.n"], out[f"{key}.text_correct"] = len(qs), sum(text[q] for q in qs)
        out[f"{key}.vision_correct"] = sum(image[q] for q in qs)
    for part in PARTS:
        qs = [q for q in text if table[q]["exam"] == 119 and table[q]["part"] == part]
        out[f"vision.119.combined.{part}.correct"] = sum(image.get(q, text[q]) for q in qs)
        out[f"vision.119.combined.{part}.n"] = len(qs)


def old_vs_new_exams(out: dict):
    """the paper's contamination proxy: mean total accuracy of the newer exams minus the older ones"""
    for name in MAIN_SERIES:
        old = statistics.fmean(out[f"acc.{name}.{e}.total.pct"] for e in OLD_EXAMS)
        new = statistics.fmean(out[f"acc.{name}.{e}.total.pct"] for e in NEW_EXAMS)
        key = f"old_vs_new_exams.{name}"
        out[f"{key}.old_mean_pct"], out[f"{key}.new_mean_pct"], out[f"{key}.diff_pp"] = old, new, new - old


def precision(answers: dict, out: dict):
    """119th v3: the three Q4_K_M CUDA runs, and BF16 minus Q4_K_M (first CUDA run)"""
    qs = answers[CUDA_RUNS[0]]
    out["precision.119.cuda_runs.identical_answers"] = sum(
        len({answers[r][q]["answer"] for r in CUDA_RUNS}) == 1 for q in qs)
    out["precision.119.cuda_runs.n"] = len(qs)
    for bf16 in ("v3", "v3_quant_test"):
        for part in PARTS:
            out[f"precision.119.{bf16}_minus_{CUDA_RUNS[0]}.{part}.delta_pp"] = (
                out[f"acc.{bf16}.119.{part}.pct"] - out[f"acc.{CUDA_RUNS[0]}.119.{part}.pct"])
    other = answers["v3_quant_test"]  # the 119th v3 run used in the original version
    out["precision.119.v3_runs.different_answers"] = sum(answers["v3"][q]["answer"] != other[q]["answer"] for q in other)
    out["precision.119.v3_runs.n"] = len(other)


def stated_in_text(out: dict):
    """percentages, ranges and differences the paper states in its text, from the counts above"""
    out["sc3.three_way_splits_pct"] = 100 * out["sc3.three_way_splits"] / out["sc3.questions"]
    for key in ("images.119", "images.all_exams"):
        out[f"{key}.pct"] = 100 * out[f"{key}.count"] / out[f"{key}.n"]
    for part in PARTS + ("total",):
        ns = [out[f"acc.raw.{e}.{part}.n"] for e in EXAMS]
        out[f"scored_questions.{part}.min"], out[f"scored_questions.{part}.max"] = min(ns), max(ns)
    ratios = [out[f"flips.{e}.ratio"] for e in EXAMS if e != 114]
    out["flips.exams_other_than_114.ratio_min"], out["flips.exams_other_than_114.ratio_max"] = min(ratios), max(ratios)
    wrong = [out[f"sc3_required_wrong.{e}.count"] for e in EXAMS if e != 118]
    out["sc3_required_wrong.exams_other_than_118.min"] = min(wrong)
    out["sc3_required_wrong.exams_other_than_118.max"] = max(wrong)
    for k in ("wrong_in_all_three", "high_conf"):
        out[f"sc3_required_wrong.118.{k}_pct"] = 100 * out[f"sc3_required_wrong.118.{k}"] / out["sc3_required_wrong.118.count"]
    for series in MAIN_SERIES:
        for part in PARTS:
            pcts = [out[f"acc.{series}.{e}.{part}.pct"] for e in EXAMS]
            key = f"acc_summary.{series}.{part}"
            out[f"{key}.min_pct"], out[f"{key}.max_pct"], out[f"{key}.mean_pct"] = min(pcts), max(pcts), statistics.mean(pcts)
    v = "vision.119"
    out[f"{v}.text_pct"] = 100 * out[f"{v}.text_correct"] / out[f"{v}.n"]
    out[f"{v}.vision_pct"] = 100 * out[f"{v}.vision_correct"] / out[f"{v}.n"]
    out[f"{v}.net"] = out[f"{v}.improved"] - out[f"{v}.worsened"]
    for b in BLOCKS:
        out[f"{v}.block.{b}.change"] = out[f"{v}.block.{b}.vision_correct"] - out[f"{v}.block.{b}.text_correct"]
    for part in PARTS:
        out[f"{v}.combined.{part}.pct"] = 100 * out[f"{v}.combined.{part}.correct"] / out[f"{v}.combined.{part}.n"]


def run_all(scored: dict, answers: dict, table: dict, out: dict):
    flips(scored, answers, table, out)
    required_wrong(scored, answers, table, out)
    three_way_splits(answers, out)
    images(answers, table, out)
    vision(scored, table, out)
    old_vs_new_exams(out)
    precision(answers, out)
    stated_in_text(out)
