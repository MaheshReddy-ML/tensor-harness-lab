"""Opt-in citation serialization for paired replay. Never used by the raw grader."""

import json
import re

from .harness import check_citations
from .storage import strict_json

_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*)\r?\n```", re.DOTALL)


def render_citations(raw: str, context: dict[str, str]) -> str:
    """Return a separate JSON rendering, or the original reply if ambiguous.

    Accept only a complete bare or fenced object. Keep the answer and every
    explicit ID in order. Check any quoted source against the retained passage.
    No labels, ID inference, partial JSON recovery or extra student calls.
    """
    visible = tuple(context)
    if len(raw) > 32768 or check_citations(raw, visible) == "visible_ids":
        return raw
    fence = _FENCE.fullmatch(raw.strip())
    try:
        obj = strict_json(fence[1] if fence else raw)
    except ValueError:
        return raw
    if not isinstance(obj, dict) or obj.keys() != {"answer", "citations"}:
        return raw
    if type(obj["answer"]) not in (str, int):
        return raw
    refs = obj["citations"]
    if not isinstance(refs, list) or not refs or len(refs) > len(context):
        return raw
    ids = []
    objects = isinstance(refs[0], dict)
    for ref in refs:
        if objects:
            if not isinstance(ref, dict) or "source_id" not in ref:
                return raw
            key = ref["source_id"]
            extra = ref.keys() - {"source_id"}
            if extra:
                if extra not in ({"source"}, {"source_text"}):
                    return raw
                quote = ref[extra.pop()]
                if (
                    not isinstance(key, str)
                    or not isinstance(quote, str)
                    or not quote.strip()
                    or quote not in context.get(key, "")
                ):
                    return raw
        else:
            key = ref
        if not isinstance(key, str) or key not in context or key in ids:
            return raw
        ids.append(key)
    result = json.dumps(
        {"answer": obj["answer"], "citations": ids}, separators=(",", ":")
    )
    return result if check_citations(result, visible) == "visible_ids" else raw


def diagnose_citations(reply: str, reason: str, *, at_cap: bool) -> str:
    """Distinguish rejected fenced objects from unparsed replies. Never repair or regrade."""
    if reason != "malformed_response":
        return reason
    if len(reply) > 32768:
        return "response_too_long"
    fence = _FENCE.fullmatch(reply.strip())
    if fence:
        try:
            if isinstance(strict_json(fence[1]), dict):
                return "fenced_object"
        except ValueError:
            pass
    return "unparsed_at_cap" if at_cap else "unparsed_below_cap"
