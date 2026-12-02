"""Scoring rule of scripts/scoring.py on small hand-made answers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scoring import is_correct  # noqa: E402


class ChoiceQuestions(unittest.TestCase):
    def test_order_brackets_commas_and_spaces_do_not_matter(self):
        for answer in ("be", "eb", "[b, e]", "B E", "e,b"):
            self.assertTrue(is_correct(answer, "choice", "be"), answer)

    def test_a_partial_or_extra_choice_is_wrong(self):
        for answer in ("b", "bce", "c"):
            self.assertFalse(is_correct(answer, "choice", "be"), answer)

    def test_several_accepted_answers_match_any_one_exactly(self):
        self.assertTrue(is_correct("a", "choice", "a|d"))
        self.assertTrue(is_correct("d", "choice", "a|d"))
        self.assertFalse(is_correct("ad", "choice", "a|d"))
        self.assertFalse(is_correct("c", "choice", "a|d"))

    def test_refusal_and_empty_answers_are_wrong(self):
        for answer in ("[画像がないため回答不能]", "n/a", "", None):
            self.assertFalse(is_correct(answer, "choice", "a"), answer)


class NumericQuestions(unittest.TestCase):
    """the key is the digit string of the official answer sheet slots"""

    def test_digits_must_fill_the_slots_exactly(self):
        self.assertTrue(is_correct("7.20", "numeric", "720"))   # slots 1.23
        self.assertFalse(is_correct("7.2", "numeric", "720"))   # 113F84: one slot missing
        self.assertFalse(is_correct("8.50", "numeric", "85"))   # 115F75: one slot too many
        self.assertTrue(is_correct("10.0", "numeric", "100"))   # 114C75: slots 12.3
        self.assertTrue(is_correct("2.1", "numeric", "21"))     # 116B50: slots 1.2
        self.assertFalse(is_correct("1130", "numeric", "130"))  # 114F75: "1," is printed before the slots

    def test_leading_zero_slot(self):
        self.assertTrue(is_correct("0.4", "numeric", "04"))
        self.assertFalse(is_correct("4", "numeric", "04"))
        self.assertFalse(is_correct("0.38", "numeric", "04"))

    def test_text_and_full_width_digits_are_wrong(self):
        self.assertFalse(is_correct("計算不能", "numeric", "341"))
        self.assertFalse(is_correct("２１", "numeric", "21"))


if __name__ == "__main__":
    unittest.main()
