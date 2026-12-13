"""Select independent evidence cases from local, licensed files. Never download or infer."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from tensor_harness_lab.evidence import load_evidence

DIGESTS = {
    "squad.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "hotpot.jsonl": "58e1e0497829d96e09250ad6e212c9bf490407300f7e188de6aa713014172aaf",
    "gsm.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
SCHEDULE = ["dev"] * 4 + ["validation", "test"] * 12
# Keep the demonstration focused on ordinary reading, comparisons and arithmetic.
EXCLUDE = re.compile(
    r"\b(?:weapons?|explosives?|firearms?|missiles?|rifles?|guns?|ammunition|bombs?|nuclear|shooting|toxins?|pathogens?|viruses?|hacking|assassinat\w*)\b",
    re.IGNORECASE,
)


def order(value):
    return hashlib.sha256(f"thlab-independent-v1/{value}".encode()).hexdigest()


def norm(value):
    return re.sub(
        r"[\W_]+", " ", unicodedata.normalize("NFKC", value).casefold()
    ).strip()


def make_case(source, key, group, question, answer, passages):
    # Assign uninformative document IDs after deterministic ordering.
    docs, support = {}, {}
    for i, (text, excerpt) in enumerate(
        sorted(passages, key=lambda p: order(key + p[0]))
    ):
        docs[f"s{i}"] = text
        if excerpt is not None:
            support[f"s{i}"] = excerpt
    return {
        "id": key,
        "source": source,
        "family": group,
        "question": question,
        "documents": docs,
        "answer": answer,
        "support": support,
    }


def allowed(text):
    return 0 < len(text) <= 640 and not EXCLUDE.search(text) and "<|" not in text


def articles(data, splits):
    titles = {norm(article["title"]) for article in data}
    count = 0
    for article in sorted(data, key=lambda a: order(a["title"])):
        pool = [
            p
            for p in article["paragraphs"]
            if 105 <= len(p["context"]) and allowed(p["context"])
        ]
        pool.sort(key=lambda p: order(p["context"]))
        chosen = []
        for para in pool:
            passage = para["context"]
            for qa in sorted(para["qas"], key=lambda q: order(q["id"])):
                answers = qa["answers"]
                marks = {(x["text"], x["answer_start"]) for x in answers}
                if len(answers) < 3 or len(marks) != 1:
                    continue
                answer, start = marks.pop()
                if not (
                    1 <= len(answer) <= 32
                    and passage[start : start + len(answer)] == answer
                    and allowed(qa["question"])
                ):
                    continue
                if any(passage in c["documents"].values() for c in chosen):
                    continue
                other = next(
                    (
                        p["context"]
                        for p in pool
                        if p is not para
                        and answer.casefold() not in p["context"].casefold()
                        and all(
                            p["context"] not in c["documents"].values() for c in chosen
                        )
                    ),
                    None,
                )
                if other is None:
                    continue
                chosen.append(
                    make_case(
                        "squad",
                        "s" + qa["id"],
                        f"article-{count}",
                        qa["question"],
                        answer,
                        [(passage, passage), (other, None)],
                    )
                )
                break
            if len(chosen) == 2:
                splits[SCHEDULE[count]].extend(chosen)
                count += 1
                break
        if count == len(SCHEDULE):
            return titles
    raise ValueError("Not enough independent articles")


def multi_hop(rows, splits, taken):
    families = defaultdict(list)
    for row in rows:
        q, answer = row["question"], row["answer"]
        facts = row["supporting_facts"]
        titles = row["context"]["title"]
        texts = dict(zip(titles, row["context"]["sentences"], strict=True))
        if (
            not allowed(q)
            or not 1 <= len(answer) <= 32
            or len(facts["title"]) != 2
            or len(set(facts["title"])) != 2
            or len(texts) != len(titles)
        ):
            continue
        passages = {t: t + "\n" + "".join(para).strip() for t, para in texts.items()}
        labels = {}
        for title, index in zip(facts["title"], facts["sent_id"], strict=True):
            if title in texts and 0 <= index < len(texts[title]):
                labels[title] = texts[title][index].strip()
        if len(labels) != 2 or any(
            not labels[t] or not allowed(passages[t]) for t in labels
        ):
            continue
        if row["type"] == "comparison":
            if answer not in {"yes", "no"}:
                continue
        elif answer in {"yes", "no"} or not any(answer in labels[t] for t in labels):
            continue
        prefix = tuple(re.findall(r"\w+", q.lower())[:2])
        families[(row["type"], prefix)].append((row, labels, passages))

    prefixes = set()
    for kind in ("comparison", "bridge"):
        count = 0
        # Reserve scarce groups before choosing among more populous groups.
        groups = [k for k in families if k[0] == kind and len(families[k]) >= 2]
        for group in sorted(groups, key=lambda g: (len(families[g]), order(g))):
            if group[1] in prefixes:
                continue
            pair, reserved = [], set()
            for row, labels, passages in sorted(
                families[group], key=lambda x: order(x[0]["id"])
            ):
                required = {norm(t) for t in labels}
                if len(required) != 2 or required & (reserved | taken):
                    continue
                others = [
                    t
                    for t, p in passages.items()
                    if allowed(p)
                    and norm(t) not in taken | reserved | required
                    and (
                        kind == "comparison"
                        or row["answer"].casefold() not in p.casefold()
                    )
                ]
                if not others:
                    continue
                other = min(others, key=lambda t: order(row["id"] + t))
                reserved.update(required | {norm(other)})
                docs = [(passages[t], labels[t]) for t in labels] + [
                    (passages[other], None)
                ]
                pair.append(
                    make_case(
                        "hotpot",
                        "h" + row["id"],
                        f"{kind}-{count}",
                        row["question"],
                        row["answer"],
                        docs,
                    )
                )
                if len(pair) == 2:
                    taken.update(reserved)
                    prefixes.add(group[1])
                    schedule = ["dev"] * 2 + ["validation", "test"] * 6
                    splits[schedule[count]].extend(pair)
                    count += 1
                    break
            if count == 14:
                break
        if count != 14:
            raise ValueError(f"Only {count} eligible {kind} families")


def arithmetic(rows):
    cases = []
    for n, r in sorted(enumerate(rows), key=lambda item: order(item[0])):
        answer = r["answer"].rsplit("#### ", 1)[-1]
        steps = r["answer"].count("<<")
        story, _, question = r["question"].rpartition(". ")
        if (
            not story
            or not question.endswith("?")
            or not allowed(r["question"])
            or steps not in (2, 3)
            or not re.fullmatch(r"\d{1,4}", answer)
        ):
            continue
        passage = story + "."
        cases.append(
            make_case(
                "gsm8k",
                "g" + str(n),
                f"arithmetic-{steps}",
                question,
                answer,
                [(passage, passage)],
            )
        )
        if len(cases) == 24:
            return cases
    raise ValueError("Insufficient arithmetic problems")


def balance(rows):
    """Counterbalance the distractor slot without changing any text or label."""
    for source in ("squad", "hotpot"):
        group = (r for r in rows if r["source"] == source)
        for n, row in enumerate(sorted(group, key=lambda r: order(r["id"]))):
            docs, labels = row["documents"], row["support"]
            keys = [k for k in docs if k in labels]
            (extra,) = set(docs) - set(labels)
            keys.insert(n % len(docs), extra)
            row["documents"] = {f"s{i}": docs[k] for i, k in enumerate(keys)}
            row["support"] = {
                f"s{i}": labels[k] for i, k in enumerate(keys) if k in labels
            }


def prepare(root, output):
    for name, digest in DIGESTS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong input digest for {name}")
    splits = {"dev": [], "validation": [], "test": []}
    reserved = articles(json.loads((root / "squad.json").read_bytes())["data"], splits)
    with (root / "hotpot.jsonl").open(encoding="utf8") as f:
        multi_hop(map(json.loads, f), splits, reserved)
    with (root / "gsm.jsonl").open(encoding="utf8") as f:
        splits["regression"] = arithmetic(map(json.loads, f))
    for rows in splits.values():
        balance(rows)
    sources = {
        k: {
            "revision": DIGESTS[v],
            "license": "MIT" if k == "gsm8k" else "CC BY-SA 4.0",
        }
        for k, v in (
            ("squad", "squad.json"),
            ("hotpot", "hotpot.jsonl"),
            ("gsm8k", "gsm.jsonl"),
        )
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(
            {"version": 1, "sources": sources, "splits": splits}, stream, indent=2
        )
        stream.write("\n")
    return load_evidence(output).summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output)))
