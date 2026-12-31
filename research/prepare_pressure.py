"""Rebuild three disjoint Phase A datasets from local annotated reading tasks."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_independent import DIGESTS, allowed, make_case, norm
from prepare_selection import opening, two_sources

from tensor_harness_lab.evidence import load_evidence
from tensor_harness_lab.rsi.experiment import plan
from tensor_harness_lab.storage import digest_json

ROOT = Path(__file__).resolve().parent
TRAIN = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
SEEDS = (101, 211, 307)


def rank(value):
    return hashlib.sha256(("context-pressure-v1/" + value).encode()).digest()


def hotpot_rows(stream, previous):
    """Keep full articles in the length band and exclude the first reading study."""
    used = {opening(c.question) for c in previous.cases if c.source == "hotpot"}
    for row in map(json.loads, stream):
        if opening(row["question"]) in used:
            continue
        ctx = row["context"]
        if len(set(ctx["title"])) != len(ctx["title"]):
            continue
        keep = [
            (title, sentences)
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True)
            if 125 <= len(title + "\n" + "".join(sentences).strip()) <= 360
        ]
        if len(keep) >= 3:
            row["context"] = {
                "title": [a for a, _ in keep],
                "sentences": [b for _, b in keep],
            }
            yield row


def reading(articles, taken, used, *, regression=False):
    """Select one task per article, or four distinct easy paragraphs for regression."""
    for article in sorted(articles, key=lambda a: rank(a["title"])):
        title = norm(article["title"])
        paras = article["paragraphs"]
        if title in taken or any(
            "s" + q["id"] in used for p in paras for q in p["qas"]
        ):
            continue
        pool = []
        for p in sorted(paras, key=lambda p: rank(p["context"])):
            text = p["context"]
            if regression:
                end = text[:330].rfind(". ")
                if end < 104:
                    continue
                text = text[: end + 1]
            elif not 160 <= len(text) <= 350:
                continue
            if allowed(text):
                pool.append((text, p["qas"]))
        rows = []
        for text, questions in pool:
            for q in sorted(questions, key=lambda q: rank(q["id"])):
                marks = {(x["text"], x["answer_start"]) for x in q["answers"]}
                if len(marks) != 1 or (regression and len(q["answers"]) < 3):
                    continue
                answer, pos = marks.pop()
                if (
                    not allowed(q["question"])
                    or not 1 <= len(answer) <= 32
                    or text[pos : pos + len(answer)] != answer
                ):
                    continue
                other = [
                    (x, None)
                    for x, _ in pool
                    if x != text and answer.casefold() not in x.casefold()
                ]
                if not regression and len(other) < 2:
                    continue
                rows.append(
                    make_case(
                        "reading" if regression else "squad",
                        "s" + q["id"],
                        "pressure-article-" + rank(title).hex()[:16],
                        q["question"],
                        answer,
                        [(text, text)] + ([] if regression else other[:2]),
                    )
                )
                break
            if len(rows) == (4 if regression else 1):
                taken.add(title)
                yield from rows
                break


def distribute(rows, offset):
    """Rotate the lone support or lone distractor across all document positions."""
    for i, row in enumerate(rows, offset):
        docs, labels = row["documents"], row["support"]
        (key,) = set(labels) if len(labels) == 1 else set(docs) - set(labels)
        keys = [k for k in docs if k != key]
        keys.insert(i % 3, key)
        row["documents"] = {f"s{j}": docs[k] for j, k in enumerate(keys)}
        row["support"] = {f"s{j}": labels[k] for j, k in enumerate(keys) if k in labels}


def prepare(source, train, previous, selection, output):
    prior, recent = load_evidence(previous), load_evidence(selection, against=previous)
    for name, data in (("independent", prior), ("selection", recent)):
        if (
            data.summary()
            != json.loads((ROOT / f"{name}-lock.json").read_bytes())["data"]
        ):
            raise ValueError("Wrong previous study for exclusion")
    for path, digest in (
        (train, TRAIN),
        (source / "squad.json", DIGESTS["squad.json"]),
        (source / "hotpot.jsonl", DIGESTS["hotpot.jsonl"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong source digest")
    articles = json.loads(train.read_bytes())["data"]
    dev = json.loads((source / "squad.json").read_bytes())["data"]
    earlier = prior.cases + recent.cases
    used = {c.id for c in earlier}
    taken = {
        norm(x.split("\n")[0])
        for c in earlier
        if c.source == "hotpot"
        for x in c.documents.values()
    }
    with (source / "hotpot.jsonl").open(encoding="utf8") as stream:
        topics = taken | {norm(a["title"]) for a in articles + dev}
        pairs = two_sources(hotpot_rows(stream, prior), recent, topics)
    kinds = ("comparison", "bridge")
    by_kind = {
        k: iter(
            [
                r
                for group in pairs.values()
                for r in group
                if r["family"].startswith("selection-" + k + "-")
            ]
        )
        for k in kinds
    }
    single = reading(articles, taken, used)
    easy = reading(dev, taken, used, regression=True)
    sources = {
        "squad": {"revision": "SQuAD train-v1.1.json", "license": "CC BY-SA 4.0"},
        "reading": dict(prior.sources["squad"]),
        "hotpot": dict(prior.sources["hotpot"]),
    }
    output.mkdir(mode=0o700)
    plans = {}
    exclude = [previous, selection]
    for i, seed in enumerate(SEEDS):
        splits = {}
        for name, n, m in (("dev", 4, 2), ("validation", 12, 6), ("test", 8, 2)):
            rows = [next(single) for _ in range(n)]
            distribute(rows, i)
            double = [next(by_kind[k]) for k in kinds for _ in range(m)]
            for r in double:
                r["family"] = r["family"].replace("selection-", "pressure-")
            distribute(double, i)
            splits[name] = rows + double
        splits["regression"] = [next(easy) for _ in range(8)]
        file = output / f"cases-{seed}.json"
        with file.open("x", encoding="utf-8", newline="\n") as f:
            json.dump({"version": 1, "sources": sources, "splits": splits}, f, indent=2)
            f.write("\n")
        for earlier_file in exclude:
            load_evidence(file, against=earlier_file)
        exclude.append(file)
        info = plan(file, seed=seed)
        plans[str(seed)] = {"data": info["data"], "plan_digest": digest_json(info)}
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "train", "previous", "selection", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(**vars(args)), indent=2))
