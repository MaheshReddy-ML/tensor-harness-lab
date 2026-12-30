"""Synthetic development fixture for checking context exposure, never a benchmark."""

import argparse
import json
from pathlib import Path


def fixture():
    dev = []
    for i, (name, instrument) in enumerate(
        zip(
            [
                "Aster",
                "Brook",
                "Coral",
                "Dale",
                "Elm",
                "Finch",
                "Grove",
                "Hill",
                "Iris",
                "June",
                "Kirk",
                "Lake",
            ],
            [
                "piano",
                "clarinet",
                "oboe",
                "violin",
                "flute",
                "trumpet",
                "guitar",
                "trombone",
                "cello",
                "harp",
                "bass",
                "drum",
            ],
            strict=True,
        )
    ):
        # A short, unrelated extraction with no pressure on the context window.
        dev.append(
            {
                "id": f"solo-{i}",
                "source": "fixture",
                "family": "orchestra",
                "question": f"What instrument does {name} play?",
                "documents": {"s0": f"{name} plays {instrument}."},
                "answer": instrument,
                "support": {"s0": f"plays {instrument}"},
            }
        )
        # Long passages compete for space. Vary the position of the distractor.
        key = 30 + i
        pier = str(12 + i)
        first = f"The {name} ferry follows route {key}."
        second = f"Route {key} uses pier {pier}."
        passages = [
            (first, "The ticket office stays open all day. " * 7),
            (second, "Travellers wait in the main hall. " * 7),
        ]
        passages.insert(
            i % 3,
            (
                None,
                f"The old port houses exhibit {i}. "
                + "There is a museum near the station. " * 7,
            ),
        )
        dev.append(
            {
                "id": f"harbour-{i}",
                "source": "fixture",
                "family": "harbour",
                "question": f"Which pier number serves the {name} ferry?",
                "documents": {
                    f"s{k}": ((text or "") + " " + extra).strip()
                    for k, (text, extra) in enumerate(passages)
                },
                "answer": pier,
                "support": {
                    f"s{k}": text for k, (text, _) in enumerate(passages) if text
                },
            }
        )
    splits = {"dev": dev}
    # The standard preflight requires all splits. These disjoint sentinels
    # are never prompted, graded, or used as validation or test evidence.
    for split, item in zip(
        ("validation", "test", "regression"), ("lamp", "ribbon", "bottle"), strict=True
    ):
        splits[split] = [
            {
                "id": item,
                "source": "fixture",
                "family": item,
                "question": f"Where is the {item}?",
                "documents": {"s0": f"The {item} is on the desk."},
                "answer": "desk",
                "support": {"s0": "on the desk"},
            }
        ]
    return {
        "version": 1,
        "sources": {"fixture": {"revision": "probe-1", "license": "Apache-2.0"}},
        "splits": splits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with parser.parse_args().output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(fixture(), out, indent=2)
        out.write("\n")
