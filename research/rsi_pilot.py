"""Generate new synthetic evidence tasks locally. No model calls or old datasets."""

import argparse
import json
import random
import string
from pathlib import Path

from tensor_harness_lab.evidence import load_evidence

# One family per topic, two instances per family. Each topic has a distinct
# entity type and attribute. Link tasks need two independently placed records.
TOPICS = {
    "dev": [
        ("museum", "city"),
        ("bakery", "specialty"),
        ("airline", "pilot", "hometown"),
        ("shelter", "animal", "color"),
    ],
    "validation": [
        ("train", "destination"),
        ("vessel", "flag"),
        ("hotel", "district"),
        ("market", "product"),
        ("bicycle", "brand"),
        ("orchard", "fruit"),
        ("hospital", "surgeon", "surname"),
        ("gallery", "painter", "birthplace"),
        ("library", "author", "nationality"),
        ("theater", "actor", "costume"),
        ("club", "coach", "language"),
        ("garage", "mechanic", "tool"),
    ],
    "test": [
        ("camp", "region"),
        ("publisher", "magazine"),
        ("cafe", "dessert"),
        ("farm", "horse", "breed"),
        ("studio", "singer", "album"),
        ("factory", "supplier", "material"),
    ],
}


def generate(seed: int) -> dict:
    rng = random.Random(seed)
    used: set[str] = set()

    def name() -> str:
        while True:
            text = "".join(
                rng.choice(chars) for chars in ("bcdfghjklmnprstv", "aeiou") * 3
            ).title()
            if text not in used:
                used.add(text)
                return text

    def record(fact: str, slot: int) -> str:
        filler = [
            f"A clerk from {name()} copied the row from an older paper ledger last week.",
            f"The filing office uses a separate index for the {name()} collection.",
            "An inspector checked the dates and returned the original copy to storage.",
        ]
        filler.insert(slot % 4, fact)
        return " ".join(filler)

    def case(split: str, index: int, topic: tuple[str, ...]) -> dict:
        entity, attribute = topic[0], topic[-1]
        target, answer = name(), name()
        if len(topic) == 2:
            question = f"What is the {attribute} of the {entity} named {target}?"
            facts = [f"The {attribute} of {entity} {target} is {answer}."]
        else:
            link, kind = name(), topic[1]
            question = (
                f"What is the {attribute} of the {kind} assigned to {entity} {target}?"
            )
            facts = [
                f"The {kind} assigned to {entity} {target} is {link}.",
                f"The {attribute} of {kind} {link} is {answer}.",
            ]
        # Place support at changing positions, with no marker in IDs or filler.
        keys = list(string.ascii_lowercase[:5])
        rng.shuffle(keys)
        start = (index + seed) % len(keys)
        support = {
            keys[(start + 2 * i) % len(keys)]: fact for i, fact in enumerate(facts)
        }
        docs = {}
        for slot, key in enumerate(keys):
            if key in support:
                fact = support[key]
            elif len(topic) == 3 and slot % 2:
                fact = f"The {topic[1]} assigned to {entity} {name()} is {name()}."
            else:
                fact = f"The {attribute} of {topic[-2]} {name()} is {name()}."
            docs[key] = record(fact, slot + index)
        return {
            "id": f"rsi-{seed}-{split}-{index}",
            "family": entity,
            "source": "synthetic",
            "question": question,
            "documents": docs,
            "answer": answer,
            "support": support,
        }

    splits = {
        split: [case(split, i, topic) for i, topic in enumerate(topics * 2)]
        for split, topics in TOPICS.items()
    }
    regression = []
    for i, (unit, change) in enumerate(
        [
            ("tickets", "sold"),
            ("coins", "spent"),
            ("parcels", "sent"),
            ("cards", "lost"),
        ]
        * 2
    ):
        owner = name()
        count, removed = rng.randint(30, 90), rng.randint(3, 19)
        fact = f"{owner} had {count} {unit} and {change} {removed} of them."
        regression.append(
            {
                "id": f"rsi-{seed}-regression-{i}",
                "family": unit,
                "source": "synthetic",
                "question": f"How many {unit} does {owner} have left? Give a number.",
                "documents": {"x": fact},
                "answer": str(count - removed),
                "support": {"x": fact},
            }
        )
    splits["regression"] = regression
    return {
        "version": 1,
        "sources": {
            "synthetic": {"revision": f"context-v1-{seed}", "license": "Apache-2.0"}
        },
        "splits": splits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new private directory")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, mode=0o700)
    for seed in (17, 43, 89):
        path = args.directory / f"cases-{seed}.json"
        path.write_text(json.dumps(generate(seed), indent=2) + "\n", encoding="utf-8")
        print(seed, load_evidence(path).summary())
