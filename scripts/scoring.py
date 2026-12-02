"""Scoring rule for one answer against one row of data/scoring_table.csv.

Follows the JMed48k scorer (arXiv 2605.22080v2, appendices A.3, B.2 and B.6):
  choice questions   lower-case, drop whitespace, square brackets and commas, then compare the letters
                     as a set (the order of a multi-select answer does not matter)
  numeric questions  keep the ASCII digits in order and compare the digit strings, which is how the
                     official answer sheet fills its digit slots (7.2 does not match 7.20 = "720")
  several accepted answers ("a|d")  correct when the answer matches any one of them exactly
  no answer or an unreadable answer stays in the denominator and is scored wrong
Questions the official notices excluded from scoring are not passed to this function.
"""
import re

_CHOICE_DROP = re.compile(r"[\s\[\],]")
_NON_DIGIT = re.compile(r"[^0-9]")


def choice_form(answer: str) -> str:
    return "".join(sorted(_CHOICE_DROP.sub("", answer.lower())))


def digit_form(answer: str) -> str:
    return _NON_DIGIT.sub("", answer)


def is_correct(answer, answer_type: str, answer_key: str) -> bool:
    if not answer:
        return False
    form = digit_form(answer) if answer_type == "numeric" else choice_form(answer)
    return form != "" and form in answer_key.split("|")
