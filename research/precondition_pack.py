"""Build fresh adaptive B versus preconditions cases for the installed pack CLI."""

import argparse
import json
from pathlib import Path

from tool_tasks import build as history_pack

from tensor_harness_lab import episodes, repair_tasks
from tensor_harness_lab.pack import load_pack
from tensor_harness_lab.react import Task

# Each family has two examples with opposite execution order. Each arithmetic
# expression requires a tool result. The template controls whether to read first.
FAMILIES = {
    "dev": [
        ("pedestal", "read", "What pedestal height is catalogued in {key}?"),
        (
            "conductor",
            "link",
            "Get the conductor name in {key}, then look up their rehearsal room number.",
        ),
        (
            "bundle",
            "+",
            "Combine {a} parcels and {b} parcels using calculate. How many parcels?",
        ),
        (
            "jetty",
            "-",
            "The dock fee is in {key}. Look it up and subtract the coupon of {b} with the calculator.",
        ),
    ],
    "validation": [
        ("carousel", "read", "Retrieve the baggage carousel number stored as {key}."),
        ("berth", "read", "Which berth did the harbour master record at {key}?"),
        (
            "tint",
            "read",
            "Report only the tint code that the paint index lists under {key}.",
        ),
        (
            "garment",
            "link",
            "Read {key} to find a tailor, then use that name to fetch the jacket size.",
        ),
        (
            "pantry",
            "link",
            "Which shelf holds the ingredient named by {key}? Consult the ingredient entry too.",
        ),
        (
            "marshal",
            "link",
            "Find the parade marshal via {key}. From the marshal record give the gate number.",
        ),
        (
            "stitch",
            "*",
            "A sewing machine makes {a} stitches each minute for {b} minutes. Calculate the count.",
        ),
        (
            "tanker",
            "-",
            "A tanker offloads {b} litres from {a}. Compute the litres left using calculate.",
        ),
        (
            "binder",
            "+",
            "Calculate the page count when an appendix of {b} pages joins a {a} page binder.",
        ),
        (
            "oarlock",
            "+",
            "An invoice in {key} lists an oar price. Retrieve it then add {b} for delivery using calculate.",
        ),
        (
            "tramline",
            "*",
            "Fetch the tram capacity from {key}. Use calculate for the capacity of {b} such trams.",
        ),
        (
            "stakes",
            "-",
            "Read the lot size in {key}. With calculate deduct {b} damaged stakes. Return the net quantity.",
        ),
    ],
    "test": [
        (
            "rainfall",
            "read",
            "How many millimetres of rain does the station archive show for {key}?",
        ),
        (
            "clapper",
            "read",
            "The film log records the take number at {key}. Give that number.",
        ),
        ("glider", "read", "Read the wingspan value from glider card {key}."),
        (
            "gallery",
            "link",
            "Follow the artist name from {key} to the artist file. Return its gallery number.",
        ),
        (
            "circuit",
            "link",
            "The circuit entry at {key} identifies a component. Use its entry to give the resistance.",
        ),
        (
            "skipper",
            "link",
            "Locate the skipper through {key}, then fetch that person's sailing time in minutes.",
        ),
        (
            "plank",
            "-",
            "A {a} cm plank loses {b} cm. Use calculate to find its final length.",
        ),
        (
            "seedling",
            "*",
            "Planting {b} rows of {a} saplings each, how many are planted altogether? Use calculate.",
        ),
        (
            "encoder",
            "+",
            "A counter reads {a} then receives {b} pulses. Use calculate to return its new reading.",
        ),
        (
            "matinee",
            "-",
            "Read available matinee seats at {key}. Use calculate to remove a booking for {b}.",
        ),
        (
            "vinyl",
            "+",
            "A record collection size is filed at {key}. With calculate include {b} new records.",
        ),
        (
            "parcelrate",
            "*",
            "Look up the charge per crate at {key}, then use calculate for the total charge on {b} crates.",
        ),
    ],
    "regression": [
        (
            "receipt",
            "echo",
            "The receipt bears serial {a}. Enter that serial as written.",
        ),
        ("metre", "echo", "Transcribe the first reading from {a} followed by {b}."),
        (
            "badgecase",
            "second",
            "Select the later identifier in this ordered pair of badge numbers, {a} then {b}.",
        ),
        (
            "footnote",
            "read",
            "A footnote references the page registered at {key}. Return the page number.",
        ),
    ],
}


def build():
    splits = {}
    for group, (name, families) in enumerate(FAMILIES.items()):
        rows = []
        for j, (family, operation, text) in enumerate(families):
            for variant in range(2):
                key, link, other = (("elm", "birch", "ash"), ("clay", "salt", "chalk"))[
                    variant
                ]
                a = 31 + group * 80 + j * 5 + variant * 3
                b = 3 + variant * 4
                needs_key = "{key}" in text
                facts, required, tools = {}, [], []
                if needs_key:
                    facts = {key: str(a), other: str(a + 11)}
                    required = [key]
                    if operation == "link":
                        facts.update({key: link, link: str(a)})
                        required.append(link)
                    if variant:
                        facts = dict(reversed(list(facts.items())))
                    tools = ["lookup"] * len(required)
                if operation in "+-*":
                    tools.append("calculate")
                    answer = {"+": a + b, "-": a - b, "*": a * b}[operation]
                else:
                    answer = b if operation == "second" else a
                rows.append(
                    {
                        "id": f"{family}-{variant}",
                        "category": family,
                        "question": text.format(key=key, a=a, b=b),
                        "facts": facts,
                        "required": required,
                        "tools": tools,
                        "answer": str(answer),
                    }
                )
        splits[name] = rows
    return {
        "version": 1,
        "context": 2048,
        "steps": 8,
        "tools": ["lookup", "calculate"],
        "scoring": "verified",
        "baseline": {"adaptive": True},
        "candidate": {"adaptive": True, "preconditions": True},
        "splits": splits,
    }


def prepare(path):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(build(), out, indent=2)
        out.write("\n")
    pack = load_pack(path)
    earlier = [t for name in FAMILIES for t in repair_tasks.tasks(name)]
    earlier.extend(
        t for name in ("dev", "validation", "test") for t in episodes.suite(name)
    )
    earlier.extend(
        Task(**t) for rows in history_pack()["splits"].values() for t in rows
    )
    repair_tasks.check_splits({"earlier": earlier, **pack.splits})
    return pack.summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(prepare(parser.parse_args().output)))
