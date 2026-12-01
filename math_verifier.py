"""Outcome-based grading of final boxed answers."""

import re
from enum import Enum
from fractions import Fraction
from functools import lru_cache

from math_verify import LatexExtractionConfig, parse, verify


class Verdict(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    MISSING_BOXED = "missing_boxed"
    UNPARSEABLE = "unparseable"


def get_last_boxed(text):
    """Return the body of the final box, including any nested LaTeX groups."""
    start = text.rfind(r"\boxed")
    if start < 0:
        return None
    start += len(r"\boxed")
    while start < len(text) and text[start].isspace():
        start += 1
    if start == len(text) or text[start] != "{":
        return None

    depth = 1
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index]
    return None


_NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?)(\s*\\?%)?")
_INTERVAL = re.compile(r"(\(|\[)\s*[^,\[\]()]+\s*,\s*[^,\[\]()]+\s*(\)|\])")
_LATEX_CONFIG = (LatexExtractionConfig(boxed_match_priority=0),)
_MAX_ANSWER_LENGTH = 1024


def _number(text):
    match = _NUMBER.fullmatch(text)
    if match:
        try:
            value = Fraction(match[1])
        except (ValueError, ZeroDivisionError):
            return None
        return value / 100 if match[2] else value
    return None


@lru_cache(maxsize=2048)
def _parse_latex(text):
    # Use the ANTLR LaTeX grammar only. No plain-expression eval fallback.
    return parse(
        r"\boxed{" + text + "}",
        extraction_config=_LATEX_CONFIG,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def compare_answers(prediction, target):
    if not isinstance(prediction, str) or not isinstance(target, str):
        return Verdict.UNPARSEABLE
    prediction = prediction.strip().strip("$").strip()
    target = target.strip().strip("$").strip()
    if not prediction or not target or max(len(prediction), len(target)) > _MAX_ANSWER_LENGTH:
        return Verdict.UNPARSEABLE
    if prediction == target:
        return Verdict.CORRECT

    pred_number, target_number = _number(prediction), _number(target)
    if pred_number is not None and target_number is not None:
        return Verdict.CORRECT if pred_number == target_number else Verdict.INCORRECT

    # Preserve open/closed endpoints even when a parser interprets a pair as a tuple.
    pred_interval = _INTERVAL.fullmatch(re.sub(r"\\(?:left|right)\s*", "", prediction))
    target_interval = _INTERVAL.fullmatch(re.sub(r"\\(?:left|right)\s*", "", target))
    if pred_interval and target_interval and pred_interval.groups() != target_interval.groups():
        return Verdict.INCORRECT

    gold = _parse_latex(target)
    answer = _parse_latex(prediction)
    if not gold or not answer:
        return Verdict.UNPARSEABLE
    return Verdict.CORRECT if verify(gold, answer) else Verdict.INCORRECT


def grade_response(response, target):
    answer = get_last_boxed(response)
    if not answer or not answer.strip():
        return Verdict.MISSING_BOXED, None
    return compare_answers(answer, target), answer
