from dataclasses import asdict, replace

import pytest

from tensor_harness_lab.repair_tasks import check_splits, manifest, tasks
from tensor_harness_lab.storage import digest_json

SPLITS = ("dev", "validation", "test", "regression")


def test_repair_split_lock():
    locked = manifest()
    assert set(locked) == set(SPLITS)
    for split in SPLITS:
        rows = tasks(split)
        assert len(rows) == 27 and len({t.category for t in rows[:9]}) == 9
        assert all(t.locality == (split == "regression") for t in rows)
        assert locked[split] == digest_json([asdict(t) for t in rows])
    with pytest.raises(ValueError):
        tasks("other")


def test_leakage_guards():
    row = tasks("dev")[1]
    changed = replace(
        row,
        id="other",
        category="other",
        question=row.question.replace("?", " ?").replace("1", "8"),
    )
    with pytest.raises(ValueError, match="similar"):
        check_splits({"train": [row], "test": [changed]})
    with pytest.raises(ValueError, match="family"):
        check_splits(
            {"train": [row], "test": [replace(changed, category=row.category)]}
        )


@pytest.mark.parametrize("split", SPLITS)
def test_labels_from_visible_inputs(split):
    """Audit labels independently from the generator's private construction variables."""
    import re
    from statistics import mode

    rows = tasks(split)
    assert len({r.question for r in rows}) == len(rows)
    for task in rows:
        q = task.question
        nums = list(map(int, re.findall(r"\d+", q)))
        words = q.rstrip(".?").split()
        f = task.facts
        assert task.tools.count("lookup") == len(task.required)
        assert task.tools.count("calculate") == int("calculate" in q)
        expected: str | int
        match task.category:
            case "badge":
                expected = f[words[7]]
            case "span" | "deadline":
                expected = nums[1] - nums[0]
            case "membership":
                expected = "no" if "square" in q else "yes"
            case "wages":
                expected = int(f["rate"]) * int(f["hours"])
            case "retry":
                expected = f["reserve"]
            case "route":
                expected = q.split("Transfer at ")[1].split()[0]
            case "vote":
                expected = mode(f.values())
            case "vault" | "postal" | "library":
                key = task.required[0]
                for required in task.required:
                    assert key == required
                    key = f[key].split()[-1]
                expected = key
            case "pairing":
                expected = divmod(nums[0], 2)[1]
            case "currency":
                expected = f[words[3]].split()[0]
            case "perimeter":
                expected = sum([nums[0]] * 4)
            case "exclusive":
                expected = "yes" if "is off." in q else "no"
            case "balance":
                expected = int(f["credit"]) - int(f["debit"])
            case "sensor":
                expected = f["manual"]
            case "union":
                (expected,) = set(f["east"].split()).intersection(f["west"].split())
            case "sequence":
                expected = 2 * nums[2] - nums[1]
            case "translation":
                expected = f["dictionary"].split(".")[0].split()[-1]
            case "bundles":
                expected = divmod(*nums)[0]
            case "ordering":
                expected = words[6]
            case "distance":
                expected = sum(map(int, f.values()))
            case "redirect":
                expected = f[f[words[2]].split()[-1]].split()[-1]
            case "assembly":
                expected = sum(nums[1:])
            case "priority":
                expected = max(f.values(), key=lambda m: int(m.split()[1])).split()[-1]
            case "parity":
                expected = "no" if sum(nums) % 2 else "yes"
            case "capital":
                expected = f["atlas"].split()[-1]
            case "square":
                expected = nums[0] ** 2
            case "spelling":
                expected = len(words[-1])
            case "alphabet":
                expected = min(f.values())
            case "reverse":
                expected = q.split(".")[0].split()[-1][::-1]
            case "ordinal":
                expected = q.split(",")[1].strip()
            case "copy":
                expected = words[-1]
            case "plural":
                expected = words[-1] + "s"
            case "rounding":
                expected = round(nums[0], -1)
            case _:
                pytest.fail("Missing independent label check")
        assert task.answer == str(expected), task.id


def test_confirmation_split_does_not_drift():
    assert (
        manifest()["test"]
        == "0b955089686d3b823bbafbfb0dc447abcf37f7b1277066aa411444cceb71b02c"
    )
