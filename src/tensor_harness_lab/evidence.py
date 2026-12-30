"""Offline preflight for labeled document studies, separate from ReAct packs."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .citation_format import diagnose_citations, render_citations
from .harness import (
    EvidenceLabel,
    check_citations,
    parse_object,
    validate_context_input,
)
from .storage import read_regular_bytes, strict_json

_SPLITS = ("dev", "validation", "test", "regression")
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_CASE = {"id", "source", "family", "question", "documents", "answer", "support"}


@dataclass(frozen=True, repr=False)
class EvidenceCase:
    """Keep source annotations and grading labels out of student inputs."""

    id: str
    split: str
    source: str
    family: str
    question: str
    documents: Mapping[str, str]
    label: EvidenceLabel


@dataclass(frozen=True, repr=False)
class EvidenceDataset:
    """Validated immutable cases and the digest of the exact file that was read."""

    cases: tuple[EvidenceCase, ...]
    sources: Mapping[str, Mapping[str, str]]
    sha256: str

    def summary(self) -> dict:
        counts = {}
        families = {}
        for split in _SPLITS:
            group = [case for case in self.cases if case.split == split]
            counts[split] = len(group)
            families[split] = len({_key(case.family) for case in group})
        return {
            "cases": counts,
            "families": families,
            "sources": len(self.sources),
            "sha256": self.sha256,
        }


def _key(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[\W_]+", " ", text).strip() or text.strip()


def _read(path: Path, limit: int) -> tuple[dict, str]:
    payload = read_regular_bytes(path, limit)
    try:
        obj = strict_json(payload.decode("utf-8"))
        # Escaped unpaired surrogates pass the JSON decoder but cannot be prompted.
        if b"\\u" in payload:
            json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise ValueError("Expected valid UTF-8 JSON without duplicate keys") from None
    if (
        not isinstance(obj, dict)
        or type(obj.get("version")) is not int
        or obj["version"] != 1
    ):
        raise ValueError("Expected a version 1 object")
    return obj, hashlib.sha256(payload).hexdigest()


def _text(value: object, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and bool(value.strip())


def _parse(raw: dict, sha: str) -> EvidenceDataset:
    if set(raw) != {"version", "sources", "splits"}:
        raise ValueError("Expected version, sources and splits")
    sources = raw["sources"]
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 64:
        raise ValueError("Declare 1 to 64 sources")
    for key, meta in sources.items():
        if (
            not _ID.fullmatch(key)
            or not isinstance(meta, dict)
            or set(meta) != {"revision", "license"}
            or not all(_text(v, 256) for v in meta.values())
        ):
            raise ValueError("Each source needs a short ID, revision and license")
    splits = raw["splits"]
    if (
        not isinstance(splits, dict)
        or set(splits) != set(_SPLITS)
        or not all(isinstance(rows, list) and rows for rows in splits.values())
        or sum(map(len, splits.values())) > 1024
    ):
        raise ValueError(
            "Include dev, validation, test and regression with 1,024 cases at most"
        )
    cases = []
    for split in _SPLITS:
        for index, row in enumerate(splits[split], 1):
            try:
                cases.append(_case(row, split, sources))
            except ValueError as exc:
                raise ValueError(f"{split} row {index} - {exc}") from None
    if {row.source for row in cases} != sources.keys():
        raise ValueError("The study has unused source declarations")
    return EvidenceDataset(
        tuple(cases),
        MappingProxyType(
            {key: MappingProxyType(value) for key, value in sources.items()}
        ),
        sha,
    )


def _case(row: dict, split: str, sources: dict) -> EvidenceCase:
    if not isinstance(row, dict) or set(row) != _CASE:
        raise ValueError("Invalid evidence case fields")
    if not isinstance(row["id"], str) or not _ID.fullmatch(row["id"]):
        raise ValueError(
            "Use short case IDs with letters, digits, hyphens or underscores"
        )
    if not isinstance(row["source"], str) or row["source"] not in sources:
        raise ValueError("Expected a declared source")
    if not _text(row["family"], 128):
        raise ValueError("Expected a nonempty family of up to 128 characters")
    docs = row["documents"]
    validate_context_input(row["question"], docs)
    if not docs or not all(t.strip() for t in docs.values()):
        raise ValueError("Provide nonempty document passages")
    label = EvidenceLabel(row["answer"], row["support"])
    label.validate(docs)
    return EvidenceCase(
        row["id"],
        split,
        row["source"],
        row["family"],
        row["question"],
        MappingProxyType(docs),
        label,
    )


def _separation(data: EvidenceDataset, previous: EvidenceDataset | None) -> None:
    ids: set[str] = set()
    questions: set[str] = set()
    owners: dict[tuple[str, str], str] = {}

    def claim(kind: str, key: str, group: str) -> None:
        if owners.setdefault((kind, key), group) != group:
            raise ValueError(f"Detected {kind} overlap between splits or studies")

    for study in (previous, data):
        if study is None:
            continue
        for row in study.cases:
            group = "prior study" if study is previous else row.split
            identifier = row.id.casefold()
            if identifier in ids:
                raise ValueError("Case ID overlap. Choose unique IDs ignoring case")
            ids.add(identifier)
            claim("family", _key(row.family), group)
            question = _key(row.question)
            if question in questions:
                raise ValueError("Duplicate question overlap after normalization")
            questions.add(question)
            claim("numeric template", re.sub(r"\d+", "#", question), group)
            for passage in row.documents.values():
                claim("passage", _key(passage), group)


def load_evidence(path: Path, *, against: Path | None = None) -> EvidenceDataset:
    """Validate all cases and optionally exclude overlap with a prior dataset."""
    previous = load_evidence(against) if against is not None else None
    raw, sha = _read(path, 8 << 20)
    data = _parse(raw, sha)
    _separation(data, previous)
    return data


def _observation(case: EvidenceCase, item: dict) -> tuple[str, dict[str, str], bool]:
    if not isinstance(item, dict) or set(item) != {
        "raw",
        "context",
        "final_output_tokens",
        "generation_cap",
    }:
        raise ValueError(
            "Expected raw, context, final_output_tokens and generation_cap"
        )
    raw, context = item["raw"], item["context"]
    tokens, cap = item["final_output_tokens"], item["generation_cap"]
    if not isinstance(raw, str) or len(raw) > 65536:
        raise ValueError("Expected response text up to 65,536 characters")
    try:
        raw.encode("utf-8")
    except UnicodeError:
        raise ValueError("Invalid response text encoding") from None
    if (
        type(tokens) is not int
        or type(cap) is not int
        or not 16 <= cap < 131072
        or not 0 <= tokens <= cap
    ):
        raise ValueError("Invalid final output count or generation cap")
    if not isinstance(context, dict) or any(
        key not in case.documents
        or not isinstance(text, str)
        or not text.strip()
        or text not in case.documents[key]
        for key, text in context.items()
    ):
        raise ValueError("Use only retained passages from the original documents")
    return raw, context, tokens == cap


def source_selection(
    label: EvidenceLabel, reply: str, context: Mapping[str, str]
) -> dict[str, bool]:
    """Measure explicit source IDs independently of the answer, with no repairs."""
    try:
        obj = strict_json(reply) if len(reply) <= 32768 else None
    except ValueError:
        obj = None
    refs = obj.get("citations") if isinstance(obj, dict) else None
    if not isinstance(refs, list) or not all(
        isinstance(ref, str) and ref.strip() for ref in refs
    ):
        refs = []
    readable = bool(refs)
    chosen = set(refs)
    required = label.support.keys()
    duplicate = readable and len(chosen) != len(refs)
    exact = readable and not duplicate and chosen == required
    return {
        "exact_ids": exact,
        "complete": exact
        and all(text in context.get(k, "") for k, text in label.support.items()),
        "missing": readable and bool(required - chosen),
        "extra": bool(chosen - required),
        "duplicate": duplicate,
        "unknown": bool(chosen - context.keys()),
        "unreadable": not readable,
    }


def _counts() -> dict:
    return {"exact": 0, "verified": 0, "invalid": 0, "diagnoses": Counter()}


def _tally(
    views: tuple[dict, ...],
    label: EvidenceLabel,
    reply: str,
    context: dict[str, str],
    at_cap: bool,
) -> bool:
    reason = label.check(reply, context)
    passed = reason == "matched_evidence"
    if passed:
        # The evidence grader already checked both conditions.
        exact, invalid = True, False
    else:
        value = (parse_object(reply) or {}).get("answer")
        exact = type(value) in (str, int) and str(value).strip() == label.answer.strip()
        invalid = check_citations(reply, tuple(context)) != "visible_ids"
    diagnosis = diagnose_citations(reply, reason, at_cap=at_cap)
    for counts in views:
        counts["exact"] += exact
        counts["verified"] += passed
        counts["invalid"] += invalid
        counts["diagnoses"][diagnosis] += 1
    return passed


def replay_evidence(
    study: EvidenceDataset, saved: Path | dict, *, sources: bool = False
) -> dict:
    """Aggregate raw and separately rendered grades from one complete local capture.

    No inference, case identifiers in the output, or writes. The supplied context
    describes what the student retained, not everything in the original file.
    """
    if type(sources) is not bool:
        raise ValueError("sources must be a boolean")
    data = _read(saved, 16 << 20)[0] if isinstance(saved, Path) else saved
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "sha256", "replies"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["sha256"] != study.sha256
    ):
        raise ValueError("Expected version 1 replies bound to this dataset digest")
    rows = data["replies"]
    if not isinstance(rows, dict) or rows.keys() != {case.id for case in study.cases}:
        raise ValueError("Provide exactly one reply for each dataset case")
    splits: dict[str, dict] = {
        name: {
            "n": 0,
            "changed": 0,
            "at_cap": 0,
            "raw": _counts(),
            "rendered": _counts(),
            "verified": {"retained": 0, "gained": 0, "lost": 0},
        }
        for name in _SPLITS
    }
    for case in study.cases:
        split = splits[case.split]
        split["n"] += 1
        try:
            raw, context, at_cap = _observation(case, rows[case.id])
        except ValueError as exc:
            raise ValueError(f"{case.split} row {split['n']} - {exc}") from None
        rendered = render_citations(raw, context)
        split["changed"] += raw != rendered
        split["at_cap"] += at_cap
        if sources:
            for name, reply in (("raw", raw), ("rendered", rendered)):
                flags = source_selection(case.label, reply, context)
                counts = split[name].setdefault("sources", Counter())
                for key, value in flags.items():
                    counts[key] += int(value)
        if raw == rendered:
            before = after = _tally(
                (split["raw"], split["rendered"]), case.label, raw, context, at_cap
            )
        else:
            before = _tally((split["raw"],), case.label, raw, context, at_cap)
            after = _tally((split["rendered"],), case.label, rendered, context, at_cap)
        if before or after:
            change = "retained" if before and after else "gained" if after else "lost"
            split["verified"][change] += 1
    return {"sha256": study.sha256, "cases": len(study.cases), "splits": splits}
