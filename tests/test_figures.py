"""scripts/generate_figures.py: every drawn value is the numbers.json value of the labelled series, a changed number
changes the picture, the same numbers give the same files, and a missing number stops the drawing."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import generate_figures as gf  # noqa: E402

NUMBERS = json.loads((REPO / "output" / "numbers.json").read_text(encoding="utf-8"))
EXAMS = list(range(112, 120))


def draw(numbers: dict) -> tuple:
    with tempfile.TemporaryDirectory() as tmp:
        drawn = gf.draw_all(numbers, Path(tmp))
        files = {name: (Path(tmp) / name).read_bytes() for name in gf.NAMES}
    return drawn, files


DRAWN, FILES = draw(NUMBERS)


class DrawnValues(unittest.TestCase):
    def test_figure1_bars_are_the_accuracy_of_the_labelled_condition(self):
        bars = DRAWN["figure1_accuracy_by_year.png"]
        for part in ("required", "general"):
            for series in ("raw", "v3", "sc3"):
                expected = [NUMBERS[f"acc.{series}.{e}.{part}.pct"] for e in EXAMS]
                self.assertEqual(bars[part][series], expected, (part, series))

    def test_figure2_points_are_sc3_minus_v3(self):
        points = DRAWN["figure2_sc3_minus_v3.png"]
        for part in ("required", "general"):
            expected = [NUMBERS[f"sc3_vs_v3.{e}.{part}.delta_pp"] for e in EXAMS]
            self.assertEqual(points[part], expected, part)

    def test_figure3_bars_are_the_119th_v3_at_each_precision(self):
        bars = DRAWN["figure3_precision_119th.png"]
        for series in ("v3", "v3_quant_test", "q4km_cuda_aws_run1", "q4km_mps"):
            expected = [NUMBERS[f"acc.{series}.119.{part}.pct"] for part in ("required", "general")]
            self.assertEqual(bars[series], expected, series)


class Pictures(unittest.TestCase):
    def test_the_same_numbers_give_the_same_files(self):
        self.assertEqual(draw(NUMBERS)[1], FILES)

    def test_one_changed_number_changes_its_figure(self):
        for name, key in (("figure1_accuracy_by_year.png", "acc.sc3.114.required.pct"),
                          ("figure2_sc3_minus_v3.png", "sc3_vs_v3.116.general.delta_pp"),
                          ("figure3_precision_119th.png", "acc.q4km_mps.119.general.pct")):
            changed = copy.deepcopy(NUMBERS)
            changed[key] += 1
            self.assertNotEqual(draw(changed)[1][name], FILES[name], key)

    def test_a_missing_number_stops_the_drawing(self):
        broken = {k: v for k, v in NUMBERS.items() if k != "acc.raw.118.general.pct"}
        with self.assertRaisesRegex(SystemExit, "acc.raw.118.general.pct"):
            draw(broken)


if __name__ == "__main__":
    unittest.main()
