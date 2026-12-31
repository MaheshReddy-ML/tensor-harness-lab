"""Audit the frozen pilot without a student, raw examples or model replies."""

import argparse
import json
from pathlib import Path

from tensor_harness_lab.rsi.evaluation import failures
from tensor_harness_lab.rsi.study import report
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "rsi-lock.json").read_bytes())


def collect(directory: Path, protocol: dict = LOCK) -> dict:
    """Export aggregate measurements only. Keep model paths and tasks local."""
    runs = {}
    for seed, pin in protocol["seeds"].items():
        run = report(directory / f"run-{seed}")
        lock = run["lock"].copy()
        if (
            run["stage"] != "test"
            or run["eligible"]
            or lock.pop("fingerprint") != protocol["model"]["fingerprint"]
            or lock.pop("runtime") != protocol["runtime"]
            or digest_json(lock) != pin["plan_digest"]
        ):
            raise ValueError("Pilot identity or terminal state does not match the lock")
        records = {}
        trials = []
        for row in run["generations"]:
            for split, observations in row["observations"].items():
                key = f"validation-{row['number']}" if split == "validation" else split
                for policy, stats in observations.items():
                    if records.setdefault(key, {}).setdefault(policy, stats) != stats:
                        raise ValueError("Cached measurement changed between rounds")
            for strategy, trial in row["strategies"].items():
                trials.append(
                    {
                        "round": row["number"],
                        "strategy": strategy,
                        "policy": trial["hypothesis"]["intervention"],
                        "parent": trial["parent"],
                        "inherited": trial["inherited"],
                        "reasons": trial["reasons"],
                        "pairs": trial["pairs"],
                    }
                )
        test = run["test"].copy()
        records["test"] = test.pop("observations")
        runs[seed] = {
            "journal_digest": run["digest"],
            "warmup": run["warmup"],
            "records": records,
            "trials": trials,
            "seal": run["seal"],
            "test": test,
        }
    return runs


def check_pair(pair, control, candidate):
    assert pair["n"] == control["n"] == candidate["n"]
    for metric in ("verified", "exact"):
        t = pair[metric]
        assert t["retained"] + t["lost"] == control[metric]
        assert t["retained"] + t["gained"] == candidate[metric]
    assert (
        pair["gain_pp"]
        == 100 * (candidate["verified"] - control["verified"]) / pair["n"]
    )
    for metric, ratio in pair["ratios"].items():
        assert ratio == candidate[metric] / control[metric]


def audit(runs):
    assert runs.keys() == LOCK["seeds"].keys()
    total_calls = total_tokens = 0
    for run in runs.values():
        records, test = run["records"], run["test"]
        used = test["used"]
        assert test["fingerprint"] == LOCK["model"]["fingerprint"]
        assert test["reasons"] and run["seal"]["stop"] == "plateau limit"
        assert set(records) == {
            "dev",
            "validation-1",
            "validation-2",
            "validation-3",
            "regression",
            "test",
        }
        for field, limit in (("calls", 512), ("tokens", 163840)):
            charged = sum(
                s[field] for group in records.values() for s in group.values()
            )
            assert charged + run["warmup"][field] == used[field] <= limit
        total_calls += used["calls"]
        total_tokens += used["tokens"]
        for block, group in records.items():
            for stats in group.values():
                assert stats["n"] == stats["calls"] == (12 if block == "test" else 8)
                assert stats["tokens"] == stats["input"] + stats["output"]
                assert stats["verified"] == stats["diagnoses"].get(
                    "matched_evidence", 0
                )
                assert 0 <= stats["verified"] <= stats["exact"] <= stats["n"]
                assert sum(stats["diagnoses"].values()) == stats["n"]
                assert 0 < stats["peak_gib"] <= 8
        assert len(run["trials"]) == 6
        for trial in run["trials"]:
            reasons = []
            for split, pairs in trial["pairs"].items():
                block = (
                    f"validation-{trial['round']}" if split == "validation" else split
                )
                group = records[block]
                assert set(pairs) == {"fifo-0", "lexical-0"}
                for policy, pair in pairs.items():
                    check_pair(pair, group[policy], group[trial["policy"]])
                    reasons.extend(
                        f"{split}/{policy}: {r}" for r in failures(pair, split)
                    )
            assert reasons and reasons == trial["reasons"]
            assert trial["parent"] == trial["inherited"] == "lexical-0"
        group = records["test"]
        for strategy in ("guided", "random"):
            proposals = [
                t["policy"] for t in run["trials"] if t["strategy"] == strategy
            ]
            assert len(set(proposals)) == 3
            assert run["seal"][strategy]["selected"] == "lexical-0"
            assert (
                run["seal"][strategy]["diagnostic"]
                == test["tested"][strategy]
                == proposals[-1]
            )
            for policy, pair in test[strategy].items():
                check_pair(pair, group[policy], group[proposals[-1]])
        check_pair(
            test["guided_vs_random_trial"],
            group[test["tested"]["random"]],
            group[test["tested"]["guided"]],
        )
    return total_calls, total_tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--private", type=Path, help="also check the original private run directories"
    )
    args = parser.parse_args()
    results = json.loads((ROOT / "rsi-results.json").read_bytes())
    if args.private and results != collect(args.private):
        raise SystemExit("Saved aggregate evidence differs from the private runs")
    calls, tokens = audit(results)
    print(
        f"Verified 3 seeds, 18 screened trials, {calls} physical calls and {tokens} tokens."
    )
