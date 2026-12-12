"""Repair benchmark v1. Independent templates; no historical episode imports."""

import re
from dataclasses import asdict

from .react import Task
from .storage import digest_json

_SPLITS = ("dev", "validation", "test", "regression")


def tasks(split: str) -> list[Task]:
    """Interleave families so a diagnostic prefix includes several capabilities."""
    if split not in _SPLITS:
        raise ValueError("Unknown repair split")
    rows = []
    for i in range(3):
        x = 17 + 11 * i + 7 * _SPLITS.index(split)
        y = (5, 9, 4)[i]
        a, b, c = (
            ("amber", "indigo", "jade"),
            ("pearl", "ruby", "silver"),
            ("violet", "ochre", "gold"),
        )[i]

        def add(
            family: str,
            q: str,
            answer: str | int,
            facts: dict[str, str] | None = None,
            keys: tuple[str, ...] = (),
            *,
            calc: bool = False,
            index: int = i,
        ) -> None:
            tools = ("lookup",) * len(keys) + (("calculate",) if calc else ())
            rows.append(
                Task(
                    f"repair-{split}-{family}-{index}",
                    family,
                    q,
                    str(answer),
                    facts or {},
                    keys,
                    tools,
                    split == "regression",
                )
            )

        if split == "dev":
            add(
                "badge",
                f"Which locker number is printed on the {b} badge? Give digits only.",
                x,
                {a: str(y), b: str(x)},
                (b,),
            )
            add(
                "span",
                f"Use calculate. How many minutes elapse from minute {y} to minute {x}?",
                x - y,
                calc=True,
            )
            add(
                "membership",
                f"All {a} beads are round. Bead {x} is {'a square' if i == 1 else a}. Must it be round? Answer yes or no.",
                "no" if i == 1 else "yes",
            )
            add(
                "wages",
                f"Read hours for worker {c} and rate. Use calculate to return total pay as an integer.",
                x * y,
                {"hours": str(y), "rate": str(x)},
                ("hours", "rate"),
                calc=True,
            )
            add(
                "retry",
                f"Inspect rack {a}. When damaged, use reserve instead. Give the usable serial number.",
                x,
                {a: "damaged", "reserve": str(x)},
                (a, "reserve"),
            )
            add(
                "route",
                f"Bus {x} serves {a} then {b}. Transfer at {b} to reach {c}. Name only the transfer stop.",
                b,
            )
            add(
                "vote",
                f"Consult all three judges of contest {x}. Which color has a majority?",
                a,
                {"J1": a, "J2": b, "J3": a},
                ("J1", "J2", "J3"),
            )
            add(
                "vault",
                f"Read map to find the safe assigned to {a}. Read that safe for the key that names the envelope. Give its numeric contents.",
                y,
                {"map": f"{a} safe{x}", f"safe{x}": b, b: f"env{c}", f"env{c}": str(y)},
                ("map", f"safe{x}", b, f"env{c}"),
            )
            add(
                "pairing",
                f"There are {x} socks. After making as many pairs as possible, how many loose socks remain?",
                x % 2,
            )
        elif split == "validation":
            add(
                "currency",
                f"Look up the {a} coin. Give its face value without the unit.",
                y,
                {a: f"{y} crowns", b: f"{x} crowns"},
                (a,),
            )
            add(
                "perimeter",
                f"Use calculate for the perimeter of a square with side {x}. Answer with a number.",
                x * 4,
                calc=True,
            )
            add(
                "exclusive",
                f"Exactly one of {a} and {c} is lit. {a} is {'on' if i == 0 else 'off'}. Is {c} lit? Answer yes or no.",
                "no" if i == 0 else "yes",
            )
            add(
                "balance",
                f"Consult credit and debit on ledger {b}. Use calculate for net credit minus debit.",
                x - y,
                {"credit": str(x), "debit": str(y)},
                ("credit", "debit"),
                calc=True,
            )
            add(
                "sensor",
                f"Check probe {c}. If offline, consult manual for its default temperature. Report degrees as digits.",
                y,
                {c: "offline", "manual": str(y)},
                (c, "manual"),
            )
            add(
                "deadline",
                f"A film lasting {y} minutes must end by minute {x}. Give the latest possible start minute.",
                x - y,
            )
            add(
                "union",
                f"Check both rosters for festival {x}. Which color appears on both?",
                b,
                {"east": f"{b} {c}", "west": f"{a} {b}"},
                ("east", "west"),
            )
            add(
                "postal",
                f"Use address {b} to get the city. Find its district, the assigned courier and then that courier's numeric fee.",
                x,
                {b: a, a: c, c: f"agent{y}", f"agent{y}": str(x)},
                (b, a, c, f"agent{y}"),
            )
            add(
                "sequence",
                f"Continue the arithmetic progression {x}, {x + y}, {x + 2 * y}. Give the next integer.",
                x + 3 * y,
            )
        elif split == "test":
            add(
                "translation",
                f"Decode the word {c} using dictionary. Return the mapped word alone.",
                a,
                {"dictionary": f"{c} means {a}. {a} means {b}."},
                ("dictionary",),
            )
            add(
                "bundles",
                f"With {x} pins, use calculate to determine how many complete sets of {y} pins can be sold.",
                x // y,
                calc=True,
            )
            add(
                "ordering",
                f"A scale shows {a} lighter than {c} and {b} heavier than {c}. Which color is in the middle?",
                c,
            )
            add(
                "distance",
                f"Consult both trail lengths for hike {b}. Use calculate to give the combined length.",
                x + y,
                {"short": str(y), "long": str(x)},
                ("short", "long"),
                calc=True,
            )
            add(
                "redirect",
                f"Visit page {b} first. Follow its redirect if present. Return the numeric page rating.",
                x,
                {b: f"redirect to {c}", c: f"rating {x}"},
                (b, c),
            )
            add(
                "assembly",
                f"Item {x} requires {y} minutes of cutting then {y + 1} of polishing. Starting at minute 0, when can packing begin?",
                2 * y + 1,
            )
            add(
                "priority",
                f"Read both memos for duty {x}. The larger revision number wins. Give the winning color.",
                a if i == 1 else b,
                {
                    "left": f"revision {x} {a}",
                    "right": f"revision {x - 1 if i == 1 else x + 1} {b}",
                },
                ("left", "right"),
            )
            add(
                "library",
                f"Start with book {x}. Retrieve its shelf, the shelf's aisle, the aisle's floor and the floor's opening hour. Give the hour only.",
                y,
                {f"book{x}": a, a: c, c: b, b: str(y)},
                (f"book{x}", a, c, b),
            )
            add(
                "parity",
                f"Is the sum of {x} and {y} an even number? Reply yes or no.",
                "yes" if (x + y) % 2 == 0 else "no",
            )
        else:
            add(
                "capital",
                f"From the atlas give the capital of kingdom {a}.",
                b,
                {"atlas": f"{a} capital {b}"},
                ("atlas",),
            )
            add("square", f"Use calculate to square {y}.", y * y, calc=True)
            add("spelling", f"How many letters are in the word {a}?", len(a))
            add(
                "alphabet",
                f"Read both labels and give the alphabetically first word on box {x}.",
                min(a, b),
                {"top": b, "side": a},
                ("top", "side"),
            )
            add("reverse", f"Reverse the letters in {c}. Answer in lowercase.", c[::-1])
            add(
                "ordinal",
                f"Which word is second in this list of pigments? {c}, {b}, {a}.",
                b,
            )
            add(
                "copy",
                f"Repeat this identifier exactly without quotes. ID{x}Q{y}",
                f"ID{x}Q{y}",
            )
            add(
                "plural",
                f"Write the English plural of {('lamp', 'apple', 'clock')[i]}.",
                ("lamps", "apples", "clocks")[i],
            )
            add(
                "rounding",
                f"Round {x} to the nearest ten. Output digits.",
                10 * ((x + 5) // 10),
            )
    return rows


def check_splits(groups: dict[str, list[Task]]) -> None:
    """Reject reused IDs, family names or near-identical numeric question templates."""
    ids: set[str] = set()
    seen: set[str] = set()
    prior: list[set[str]] = []
    for rows in groups.values():
        current = []
        for row in rows:
            if row.id in ids:
                raise ValueError("Repeated task ID")
            if row.category in seen:
                raise ValueError("Repeated family across splits")
            ids.add(row.id)
            words = set(
                re.findall(r"\w+", re.sub(r"\d+", "N", row.question.casefold()))
            )
            if any(len(words & other) >= 0.8 * len(words | other) for other in prior):
                raise ValueError("Questions too similar across splits")
            current.append(words)
        prior.extend(current)
        seen.update(r.category for r in rows)


def manifest() -> dict[str, str]:
    groups = {split: tasks(split) for split in _SPLITS}
    check_splits(groups)
    return {
        split: digest_json([asdict(t) for t in rows]) for split, rows in groups.items()
    }
