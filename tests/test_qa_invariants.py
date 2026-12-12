"""Guard paired significance, numeric answers, and the generation boundary."""

import json
import math
from dataclasses import replace

import pytest

from tensor_harness_lab.backend import Generation
from tensor_harness_lab.benchmark import Task, compare, evaluate
from tensor_harness_lab.demo import ToyStudent
from tensor_harness_lab.harness import Harness, answer


@pytest.mark.parametrize("wins, losses", [(3, 0), (9, 1), (10_120, 9_880)])
def test_paired_p_value_matches_exact_binomial_tail(wins, losses):
    (row,) = evaluate(
        ToyStudent(), Harness(), [Task("example", "Which value?", {}, "unknown")]
    )
    old = [replace(row, id=str(i), exact=i >= wins) for i in range(wins + losses)]
    new = [replace(row, id=str(i), exact=i < wins) for i in range(wins + losses)]
    n = wins + losses
    if n < 100:
        numerator = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    else:
        term = numerator = 1
        for k in range(1, min(wins, losses) + 1):
            term = term * (n - k + 1) // k
            numerator += term
    expected = min(1.0, numerator / (1 << (n - 1)))
    assert compare(old, new)["exact_p"] == expected


@pytest.mark.parametrize(
    "prediction, expected, correct",
    [
        ("-10%", "10%", False),
        ("1e-3", "1e+3", False),
        ("3/4", "3-4", False),
        ("−5 kg", "5 kg", False),
        ("−٥ kg", "-5 kg", True),
        ("-1.5", "1.5", False),
        ("1 5", "1.5", False),
        ("-1.5", "-1.5", True),
        ("+1.5", "1.5", True),
        ("−1.5", "-1.5", True),
        ("-١.٥", "-1.5", True),
        ("1.50", "1.5", False),
        ("Well-known.", "well known", True),
    ],
)
def test_normalized_exact_match_preserves_signed_decimal_content(
    prediction, expected, correct
):
    class DecimalStudent(ToyStudent):
        def generate(self, tokens, cap):
            return Generation(
                json.dumps({"answer": prediction, "citations": []}), 10, 0.0
            )

    (row,) = evaluate(
        DecimalStudent(), Harness(), [Task("amount", "Which amount?", {}, expected)]
    )
    assert row.exact is correct


@pytest.mark.parametrize(
    "generation, message",
    [
        (None, "Generation"),
        (Generation(b"not text", 1, 0.0), "text"),
        (Generation("answer", -1, 0.0), "output_tokens"),
        (Generation("answer", True, 0.0), "output_tokens"),
        (Generation("answer", 1, float("nan")), "seconds"),
        (Generation("answer", 1, 10**1000), "seconds"),
        (Generation("answer", 1, 0.0, peak_gib=float("inf")), "peak_gib"),
        (Generation("answer", 1, 0.0, processed_tokens=-1), "processed_tokens"),
    ],
)
def test_generation_validation_reports_invalid_field(generation, message):
    class InvalidStudent(ToyStudent):
        def generate(self, tokens, cap):
            return generation

    with pytest.raises((TypeError, ValueError), match=message):
        answer(InvalidStudent(), Harness(), "Which value?", {})
