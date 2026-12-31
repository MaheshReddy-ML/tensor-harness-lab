"""Generate fresh paired tool-use families. No model calls or private data."""

import argparse
import json
from pathlib import Path

from tensor_harness_lab import episodes, repair_tasks
from tensor_harness_lab.pack import load_pack

# Each arithmetic question needs one successful calculator result. Each lookup
# has an unrelated key as well as the required entry. The student receives
# the question and the visible key names, never the answer or milestones.
QUERIES = {
    "dev": [
        ("kiln", "Read the kiln temperature from {key}.", "read"),
        (
            "mosaic",
            "A mural has {a} tiles. Use the calculator to add {b} more. How many tiles now?",
            "+",
        ),
        (
            "shuttle",
            "Find the shuttle fare at {key}. Calculate the fare after a discount of {b}.",
            "-",
        ),
        (
            "grotto",
            "The cave map for {key} points to another entry. Return the depth in that entry.",
            "link",
        ),
    ],
    "validation": [
        ("falcon", "Look up the falcon band number filed under {key}.", "read"),
        (
            "kilometre",
            "What distance is printed on the trail marker recorded as {key}?",
            "read",
        ),
        (
            "loom",
            "There are {a} looms with {b} spindles apiece. Calculate the total number of spindles.",
            "*",
        ),
        (
            "kiosk",
            "A kiosk issued {a} stubs and cancelled {b}. Use calculate to find the remaining count.",
            "-",
        ),
        (
            "reservoir",
            "Read {key} for the reservoir level. Use the calculator for a rise of {b} units. What is the new level?",
            "+",
        ),
        (
            "lantern",
            "The lantern count per row is stored at {key}. Compute the total across {b} rows using calculate.",
            "*",
        ),
        (
            "reef",
            "Use the reef name in {key} to look up its coral count. Give the count only.",
            "link",
        ),
        (
            "baton",
            "Fetch the relay team in {key}, then return the lane assigned to that team.",
            "link",
        ),
    ],
    "test": [
        (
            "telescope",
            "Which aperture size is listed for the telescope in {key}?",
            "read",
        ),
        ("cabin", "Consult {key} and give just the cabin identifier.", "read"),
        (
            "orchid",
            "Calculate how many whole trays of {b} plants can be filled from {a} orchids.",
            "//",
        ),
        (
            "fountain",
            "Use calculate for {a} litres plus {b} litres in a fountain. Return the volume.",
            "+",
        ),
        (
            "costume",
            "A rental price is indexed by {key}. Read it and calculate what remains after a rebate of {b}.",
            "-",
        ),
        (
            "comet",
            "Use {key} for the number of stars on a chart. With calculate, find the remainder when split into groups of {b}.",
            "%",
        ),
        (
            "piano",
            "Trace the piano maker code in {key} to its matching record. What is the year number there?",
            "link",
        ),
        (
            "rally",
            "Which rank belongs to the rally crew named by the record at {key}? Consult both entries.",
            "link",
        ),
    ],
    "regression": [
        ("folio", "Copy the folio number {a} exactly.", "copy"),
        (
            "beadbox",
            "A chest contains {a} beads. Return the stated count without calculation.",
            "copy",
        ),
        (
            "archive",
            "From the two values {a} and {b}, repeat only the second.",
            "second",
        ),
        (
            "almanac",
            "Use index {key} to read the calendar week in the almanac.",
            "read",
        ),
    ],
}


def build():
    splits = {}
    for group, (name, templates) in enumerate(QUERIES.items()):
        cases = []
        for i in range(3):
            for j, (family, template, kind) in enumerate(templates):
                a = 53 + group * 37 + j * 3 + i * 9
                b = (4, 7, 5)[i]
                keys = ("dune", "moss", "pine")
                key, link, other = keys[i:] + keys[:i]
                q = template.format(key=key, a=a, b=b)
                facts, required, tools = {}, [], []
                if "{key}" in template:
                    facts = {key: str(a), other: str(a + 13)}
                    required = [key]
                    if kind == "link":
                        facts.update({key: link, link: str(a)})
                        required.append(link)
                    tools = ["lookup"] * len(required)
                results = {"+": a + b, "-": a - b, "*": a * b, "//": a // b, "%": a % b}
                if kind in results:
                    tools.append("calculate")
                answer = results.get(kind, b if kind == "second" else a)
                cases.append(
                    {
                        "id": f"{family}-{i}",
                        "question": q,
                        "category": family,
                        "answer": str(answer),
                        "facts": facts,
                        "required": required,
                        "tools": tools,
                    }
                )
        splits[name] = cases
    return {
        "version": 1,
        "context": 2048,
        "steps": 8,
        "tools": ["lookup", "calculate"],
        "scoring": "verified",
        "baseline": {"adaptive": True},
        "candidate": {"adaptive": True, "compact": True},
        "splits": splits,
    }


def prepare(path):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(build(), out, indent=2)
        out.write("\n")
    pack = load_pack(path)
    old = [case for split in QUERIES for case in repair_tasks.tasks(split)]
    old.extend(
        c for split in ("dev", "validation", "test") for c in episodes.suite(split)
    )
    repair_tasks.check_splits({"earlier": old, **pack.splits})
    return pack.summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(prepare(parser.parse_args().output)))
