"""Check the manuscript's harness figures against its frozen summary files."""

import csv
import json
import math
import sys
from pathlib import Path


def audit(directory):
    with (directory / "results.csv").open(newline="") as source:
        all_rows = list(csv.DictReader(source))
    rows = {
        r["arm"]: r for r in all_rows if r["model"] == "pooled" and r["subset"] == "all"
    }
    expected = {
        "unmanaged": (43, 2, 2502464, 12051, 319),
        "automatic": (31, 0, 2017174, None, None),
        "model_driven": (35, 3, 4930603, 18118, None),
        "instructions": (14, 2, None, None, None),
        "optimized": (21, 4, 1777390, 20400, 203),
        "bm25": (37, 6, 2493213, 12805, 310),
        "no_trim": (16, 2, None, None, None),
        "no_instructions": (38, 3, 1781325, 11718, 325),
    }
    assert rows.keys() == expected.keys()
    for arm, metrics in expected.items():
        row = rows[arm]
        assert int(row["n"]) == 384
        for field, value in zip(
            ("correct", "grounded", "input_tokens", "output_tokens", "schema_ok"),
            metrics,
            strict=True,
        ):
            if value is not None:
                assert int(row[field]) == value, (arm, field, row[field], value)

    def total(arm):
        return sum(int(rows[arm][field]) for field in ("input_tokens", "output_tokens"))

    optimized = rows["optimized"]
    base = rows["no_instructions"]
    assert round(int(base["input_tokens"]) / 384) == 4639
    assert round(total("no_instructions") / 38, -2) == 47200
    assert round(total("optimized") / 21) == 85609
    assert total("optimized") - total("no_instructions") == 4747
    for comparator, reduction in [
        ("unmanaged", "29.0"),
        ("automatic", "11.9"),
        ("model_driven", "64.0"),
        ("bm25", "28.7"),
    ]:
        saving = 100 * (
            1 - int(optimized["input_tokens"]) / int(rows[comparator]["input_tokens"])
        )
        assert f"{saving:.1f}" == reduction, (comparator, saving)
    expected_retentions = {
        "optimized": 97.5,
        "unmanaged": 86.3,
        "bm25": 99.8,
        "no_instructions": 97.9,
    }
    for arm, percentage in expected_retentions.items():
        assert round(100 * float(rows[arm]["full_retention"]), 1) == percentage
    assert int(optimized["calls"]) == 384 and int(rows["model_driven"]["calls"]) == 768
    assert (int(base["input_tokens"]) - int(optimized["input_tokens"])) == 3935

    report = json.loads((directory / "results.json").read_text())
    frontier = {
        arm
        for arm, row in rows.items()
        if not any(
            int(other_row["correct"]) >= int(row["correct"])
            and total(other) <= total(arm)
            and (
                int(other_row["correct"]) > int(row["correct"])
                or total(other) < total(arm)
            )
            for other, other_row in rows.items()
        )
    }
    assert (
        frontier
        == set(report["frontier"]["pooled:all"])
        == {"unmanaged", "no_instructions"}
    )
    contrasts = {
        r["comparator"]: r["accuracy"]
        for r in report["contrasts"]
        if r["model"] == "pooled"
    }
    for comparator, displayed in {
        "bm25": (-4.17, -6.77, -1.56),
        "no_instructions": (-4.43, -7.03, -1.82),
    }.items():
        contrast = contrasts[comparator]
        values = (contrast["effect"], *contrast["ci95"])
        assert tuple(round(100 * value, 2) for value in values) == displayed
        assert math.isclose(values[0], (21 - int(rows[comparator]["correct"])) / 384)
    print(
        "Checked locked eight-arm counts, inputs, effort, retention, effect intervals and pooled frontier."
    )


if __name__ == "__main__":
    audit(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "research"
    )
