"""Select unused annotated examples from the pinned local reading and math files."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from prepare_independent import DIGESTS, allowed, balance, make_case, norm

from tensor_harness_lab.evidence import load_evidence


def rank(text):
    return hashlib.sha256(("source-first-v1/" + text).encode()).digest()


def opening(question):
    return tuple(re.findall(r"\w+", question.lower())[:2])


def two_sources(rows, prior, taken):
    prefixes = {opening(c.question) for c in prior.cases if c.source == "hotpot"}
    used = {c.id for c in prior.cases}
    groups = {"comparison": [], "bridge": []}
    for row in sorted(rows, key=lambda r: rank(r["id"])):
        kind, q, answer = row["type"], row["question"], row["answer"]
        key = "h" + row["id"]
        if (
            kind not in groups
            or len(groups[kind]) >= 30
            or key in used
            or not allowed(q)
            or not 1 <= len(answer) <= 32
            or opening(q) in prefixes
        ):
            continue
        facts, context = row["supporting_facts"], row["context"]
        articles = dict(zip(context["title"], context["sentences"], strict=True))
        if len(articles) != len(context["title"]) or len(facts["title"]) != 2:
            continue
        support = {
            t: articles[t][i].strip()
            for t, i in zip(facts["title"], facts["sent_id"], strict=True)
            if t in articles and 0 <= i < len(articles[t])
        }
        titles = {norm(t) for t in support}
        docs = {t: t + "\n" + "".join(parts).strip() for t, parts in articles.items()}
        if (
            len(titles) != 2
            or titles & taken
            or any(not allowed(docs[t]) or not support[t] for t in support)
        ):
            continue
        if kind == "comparison":
            if answer not in {"yes", "no"}:
                continue
        elif answer in {"yes", "no"} or not any(
            answer in line for line in support.values()
        ):
            continue
        others = [
            t
            for t, p in docs.items()
            if norm(t) not in taken | titles
            and allowed(p)
            and (kind == "comparison" or answer.casefold() not in p.casefold())
        ]
        if not others:
            continue
        other = min(others, key=lambda t: rank(key + t))
        taken.update(titles | {norm(other)})
        prefixes.add(opening(q))
        groups[kind].append(
            make_case(
                "hotpot",
                key,
                f"selection-{kind}-{len(groups[kind])}",
                q,
                answer,
                [(docs[t], line) for t, line in support.items()]
                + [(docs[other], None)],
            )
        )
        if all(len(group) == 30 for group in groups.values()):
            break
    if any(len(group) != 30 for group in groups.values()):
        raise ValueError("Insufficient disjoint pairs")
    result = {}
    for name, lo, hi in (("dev", 0, 6), ("validation", 6, 18), ("test", 18, 30)):
        result[name] = []
        for group in groups.values():
            part = group[lo:hi]
            balance(part)
            result[name].extend(part)
    return result


def reading(articles, old_ids):
    """One extraction per previously unused article, three agreeing annotations."""
    out = []
    for article in sorted(articles, key=lambda a: rank(a["title"])):
        paras = article["paragraphs"]
        if any("s" + qa["id"] in old_ids for p in paras for qa in p["qas"]):
            continue
        found = False
        for para in sorted(paras, key=lambda p: rank(p["context"])):
            text = para["context"]
            if not allowed(text) or len(text) < 105:
                continue
            for qa in sorted(para["qas"], key=lambda x: rank(x["id"])):
                agree = {(x["text"], x["answer_start"]) for x in qa["answers"]}
                if (
                    len(agree) != 1
                    or len(qa["answers"]) < 3
                    or not allowed(qa["question"])
                ):
                    continue
                answer, pos = agree.pop()
                if (
                    not 1 <= len(answer) <= 32
                    or text[pos : pos + len(answer)] != answer
                ):
                    continue
                other = next(
                    (
                        p["context"]
                        for p in paras
                        if p is not para
                        and allowed(p["context"])
                        and answer.casefold() not in p["context"].casefold()
                    ),
                    None,
                )
                if other:
                    out.append(
                        make_case(
                            "squad",
                            "s" + qa["id"],
                            f"selection-article-{len(out)}",
                            qa["question"],
                            answer,
                            [(text, text), (other, None)],
                        )
                    )
                    found = True
                    break
            if found:
                break
        if len(out) == 12:
            balance(out)
            return out
    raise ValueError("Insufficient fresh articles")


def math_cases(rows, old_ids):
    cases = []
    for i, r in sorted(enumerate(rows), key=lambda item: rank(str(item[0]))):
        key = "g" + str(i)
        story, _, question = r["question"].rpartition(". ")
        steps = r["answer"].count("<<")
        answer = r["answer"].rsplit("#### ", 1)[-1]
        if (
            key in old_ids
            or steps not in (4, 5)
            or not story
            or not question.endswith("?")
            or not allowed(r["question"])
            or not re.fullmatch(r"\d{1,4}", answer)
        ):
            continue
        passage = story + "."
        cases.append(
            make_case(
                "gsm8k",
                key,
                f"selection-math-{steps}",
                question,
                answer,
                [(passage, passage)],
            )
        )
        if len(cases) == 12:
            return cases
    raise ValueError("Insufficient fresh math questions")


def prepare(root, previous, output):
    previous_lock = json.loads(
        Path(__file__).with_name("independent-lock.json").read_bytes()
    )
    prior = load_evidence(previous)
    if prior.summary() != previous_lock["data"]:
        raise ValueError("Expected the previous locked study for exclusion")
    for name, digest in DIGESTS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected input digest")
    articles = json.loads((root / "squad.json").read_bytes())["data"]
    taken = {
        norm(doc.split("\n")[0])
        for c in prior.cases
        if c.source == "hotpot"
        for doc in c.documents.values()
    }
    taken.update(norm(a["title"]) for a in articles)
    with (root / "hotpot.jsonl").open(encoding="utf-8") as stream:
        splits = two_sources(map(json.loads, stream), prior, taken)
    old_ids = {c.id for c in prior.cases}
    with (root / "gsm.jsonl").open(encoding="utf-8") as stream:
        splits["regression"] = reading(articles, old_ids) + math_cases(
            map(json.loads, stream), old_ids
        )
    doc = {
        "version": 1,
        "sources": {k: dict(v) for k, v in prior.sources.items()},
        "splits": splits,
    }
    with output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(doc, out, indent=2)
        out.write("\n")
    return load_evidence(output, against=previous).summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.previous, args.output)))
