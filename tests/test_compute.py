"""scripts/compute_numbers.py on copies of data/: stops with a reason on broken inputs, does not depend on row
order, and applies the official treatments (excluded, correct_only, several answers, text_differs)."""
import csv
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from compute_numbers import compute  # noqa: E402
from inputs import InputError  # noqa: E402

BASELINE = compute(REPO / "data")


class DataCopy:
    """a temporary copy of data/ whose CSV files can be edited row by row"""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "data"
        shutil.copytree(REPO / "data", self.dir)
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def edit(self, name: str, change):
        path = self.dir / name
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        fields = list(rows[0])
        rows = change(rows)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def set_answer(self, condition: str, question_id: str, answer: str):
        def change(rows):
            for r in rows:
                if r["condition"] == condition and r["question_id"] == question_id and r["primary"] == "true":
                    r["answer"] = answer
            return rows
        self.edit("model_answers.csv", change)


class StopsWithReason(unittest.TestCase):
    def assert_stops(self, name: str, change, reason: str):
        with DataCopy() as d:
            d.edit(name, change)
            with self.assertRaisesRegex(InputError, reason):
                compute(d.dir)

    def test_a_condition_removed(self):
        self.assert_stops("model_answers.csv", lambda rows: [r for r in rows if r["condition"] != "sc3_vision"], "series")

    def test_a_row_removed(self):
        self.assert_stops("model_answers.csv", lambda rows: rows[:100] + rows[101:], "missing")

    def test_a_row_duplicated(self):
        self.assert_stops("model_answers.csv", lambda rows: rows + [rows[5000]], "duplicate")

    def test_answers_empty(self):
        self.assert_stops("model_answers.csv", lambda rows: [], "empty")

    def test_an_exam_missing_from_the_thresholds(self):
        self.assert_stops("official_thresholds.csv", lambda rows: rows[:-1], "112-119")

    def test_an_unknown_treatment(self):
        def change(rows):
            rows[0]["treatment"] = "dropped"
            return rows
        self.assert_stops("scoring_table.csv", change, "unknown treatment")

    def test_points_that_no_longer_add_up_to_the_official_maximum(self):
        def change(rows):
            rows[0]["points"] = "3"
            return rows
        self.assert_stops("scoring_table.csv", change, "maximum")


    def test_an_sc3_sample_missing(self):
        def change(rows):
            next(r for r in rows if r["condition"] == "sc3" and r["primary"] == "true")["sample_3"] = ""
            return rows
        self.assert_stops("model_answers.csv", change, "numbers of samples")


class RowOrder(unittest.TestCase):
    def test_shuffled_rows_give_the_same_numbers(self):
        with DataCopy() as d:
            for name in ("model_answers.csv", "scoring_table.csv", "official_thresholds.csv"):
                d.edit(name, lambda rows: random.Random(7).sample(rows, len(rows)))
            self.assertEqual(compute(d.dir), BASELINE)


class KnownCounts(unittest.TestCase):
    def test_the_two_119th_v3_runs_differ_in_36_answers(self):
        """36 was counted separately from the original answer files (correction record 08, 2026-12-03)"""
        self.assertEqual(BASELINE["precision.119.v3_runs.different_answers"], 36)
        self.assertEqual(BASELINE["precision.119.v3_runs.n"], 400)

    def test_the_official_passing_scores_are_the_threshold_table(self):
        with (REPO / "data" / "official_thresholds.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for part in ("required", "general"):
                    got = (BASELINE[f"official.{r['exam']}.{part}.pass"], BASELINE[f"official.{r['exam']}.{part}.max"])
                    self.assertEqual(got, (int(r[f"{part}_pass"]), int(r[f"{part}_max"])), (r["exam"], part))

    def test_each_condition_effect_is_the_later_condition_minus_the_earlier(self):
        for new, base in (("sc3", "v3"), ("v3", "raw")):
            for e in range(112, 120):
                want = BASELINE[f"acc.{new}.{e}.general.pct"] - BASELINE[f"acc.{base}.{e}.general.pct"]
                self.assertEqual(BASELINE[f"{new}_vs_{base}.{e}.general.delta_pp"], want, (new, base, e))

    def test_the_accuracy_summary_spans_the_eight_examinations(self):
        for series in ("raw", "v3", "sc3"):
            for part in ("required", "general"):
                pcts = [BASELINE[f"acc.{series}.{e}.{part}.pct"] for e in range(112, 120)]
                self.assertEqual(BASELINE[f"acc_summary.{series}.{part}.min_pct"], min(pcts))
                self.assertEqual(BASELINE[f"acc_summary.{series}.{part}.max_pct"], max(pcts))


class OfficialTreatments(unittest.TestCase):
    def changed(self, condition: str, question_id: str, answer: str) -> dict:
        with DataCopy() as d:
            d.set_answer(condition, question_id, answer)
            new = compute(d.dir)
        return {k: (BASELINE[k], v) for k, v in new.items() if BASELINE[k] != v}

    def test_an_excluded_question_is_not_scored(self):
        self.assertEqual(self.changed("raw", "112A43", "b"), {})  # 112A43: excluded by the 112th notice

    def test_excluded_questions_are_outside_the_denominator(self):
        with (REPO / "data/scoring_table.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for exam in range(112, 120):
            for part in ("required", "general"):
                scored = sum(r["exam"] == str(exam) and r["part"] == part and r["treatment"] != "excluded" for r in rows)
                for series in ("raw", "v3", "sc3"):
                    self.assertEqual(BASELINE[f"acc.{series}.{exam}.{part}.n"], scored, (series, exam, part))

    def test_correct_only_is_scored_normally_in_accuracy_and_drops_from_the_points_when_wrong(self):
        self.assertEqual(BASELINE["points.raw.112.required.max"], 199)  # raw answered 112E6 wrong
        self.assertEqual(BASELINE["points.raw.112.required.pass_mark"], 159.2)
        diff = self.changed("raw", "112E6", "d")
        self.assertEqual(diff["acc.raw.112.required.correct"], (81, 82))
        self.assertEqual(diff["points.raw.112.required.max"], (199, 200))
        self.assertEqual(diff["points.raw.112.required.pass_mark"], (159.2, 160.0))

    def test_several_official_answers_accept_each_one(self):
        self.assertEqual(self.changed("raw", "119E28", "c"), {})  # a and c are both correct

    def test_text_differs_is_scored_with_the_key_of_the_local_text(self):
        # raw answered 112F9 "b", the key of the local text; "d" is the key of the exam's own text
        before = BASELINE["acc.raw.112.general.correct"]
        diff = self.changed("raw", "112F9", "d")
        self.assertEqual(diff["acc.raw.112.general.correct"], (before, before - 1))


if __name__ == "__main__":
    unittest.main()
