"""Local, bounded causal probes on development prompts only."""

from dataclasses import asdict, replace

import numpy as np

from .backend import Student
from .probes import checked_patch, compile_trial
from .react import RepairPolicy, step_prompt
from .storage import digest_json
from .weights import Limits, validate_permissions

DOSES = (0.025, 0.05)


def projection(
    student: Student,
    allowed: dict,
    name: str,
    original: tuple,
    alternative: tuple,
    dose: float,
) -> dict:
    """Move the projection output toward a contrast using up to four input features."""
    validate_permissions(allowed, [])
    if name not in allowed or dose not in DOSES:
        raise ValueError("Unpermitted tensor or dose")
    x, y = (np.asarray(a, dtype=float) for a in original)
    shape = tuple(student.snapshot_tensor(name).shape)
    if (
        len(shape) != 2
        or not 0 < np.prod(shape) <= Limits().matrix_entries
        or (allowed[name] and max(allowed[name]) >= shape[1])
        or x.shape != (shape[1],)
        or y.shape != (shape[0],)
        or np.shape(alternative[0]) != x.shape
        or np.shape(alternative[1]) != y.shape
        or any(not np.isfinite(v).all() for v in (*original, *alternative))
    ):
        raise ValueError("Invalid projection dimensions or data")
    dx = x - np.asarray(alternative[0], dtype=float)
    dy = np.asarray(alternative[1], dtype=float) - y
    permitted = range(x.size) if allowed[name] is None else allowed[name]
    cols = sorted(permitted, key=lambda c: (-abs(dx[c]), c))[:4]
    if not cols or not np.any(dx[cols]):
        raise ValueError("No permitted activation contrast")

    def unit(v):
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or not norm:
            raise ValueError("No finite intervention direction")
        return v / norm

    # Positive projection along the original feature vector, never an answer embedding.
    size = float(np.linalg.norm(student.tensor(name)[:, cols].astype(float)))
    return {
        "op": "rank_one",
        "tensor": name,
        "columns": cols,
        "left": unit(dy).tolist(),
        "right": unit(x[cols]).tolist(),
        "strength": min(1.0, dose * size),
    }


def compile_patches(student, allowed, operation):
    return compile_trial(student, allowed, [], [operation] if operation else [])


def distribution(student, tokens, *, patched=None):
    if not callable(getattr(student, "logits", None)):
        return None
    if len(tokens) > min(2048, student.context_limit):
        raise ValueError("Probe exceeds context")
    raw = (
        student.logits(tokens)
        if patched is None
        else student.patched_logits(tokens, *patched)
    )
    logits = np.asarray(raw, dtype=float)
    if logits.ndim != 1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("Invalid action logits")
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {
        action: {"token": i, "logit": float(logits[i]), "probability": float(p[i])}
        for action in ("lookup", "calculate", "finish")
        if (ids := student.encode(action)) and 0 <= (i := ids[0]) < len(logits)
    }


def probe(student, allowed, task, prefix, base):
    """Probe first action-token probabilities conditioned on an explicit JSON prefix."""
    validate_permissions(allowed, [])
    marker = student.encode('{"action":"')
    a = step_prompt(student, task, base, prefix) + marker
    b = (
        step_prompt(
            student,
            task,
            RepairPolicy(adaptive=True, schema=True, preconditions=True),
            prefix,
        )
        + marker
    )
    result = {
        "base": distribution(student, a),
        "schema": distribution(student, b),
        "layers": {},
    }
    for name, cols in allowed.items():
        shape = student.snapshot_tensor(name).shape
        if (
            len(shape) != 2
            or np.prod(shape) > Limits().matrix_entries
            or not name.endswith(".weight")
            or (cols and max(cols) >= shape[1])
        ):
            raise ValueError("Invalid projection permission")
        module = name.removesuffix(".weight")
        x = student.activation(module, a)
        y = student.activation(module, b)
        info: dict = {
            "shape": list(shape),
            "input_delta": float(np.linalg.norm(x[0] - y[0])),
            "output_delta": float(np.linalg.norm(x[1] - y[1])),
            "doses": [],
        }
        result["layers"][name] = info
        if not info["input_delta"] or not info["output_delta"] or cols == []:
            continue
        if callable(getattr(student, "patched_logits", None)):
            info["activation_patch"] = distribution(student, a, patched=(module, y[1]))
        for scale in DOSES:
            operation = projection(student, allowed, name, x, y, scale)
            patches, detail = compile_patches(student, allowed, operation)
            with checked_patch(student, patches["targeted"]) as record:
                info["doses"].append(
                    {
                        "dose": scale,
                        "operation": operation,
                        "detail": detail,
                        "native": record,
                        "distribution": distribution(student, a),
                    }
                )
    return result


def replays(student, task, baseline, index, base, roll):
    """Single-factor suffix probes. A changed trajectory is not proof of a root cause."""
    prefix = baseline["steps"][:index]
    if (
        digest_json(step_prompt(student, task, base, prefix))
        != baseline["steps"][index]["prompt_hash"]
    ):
        raise ValueError("Boundary prompt drift")
    policies = {
        "unchanged": base,
        "format": RepairPolicy(adaptive=True, normalize=True),
        "context": replace(base, evidence_first=True, compact=True),
        "schema": RepairPolicy(adaptive=True, schema=True),
        "preconditions": RepairPolicy(adaptive=True, preconditions=True),
        "no_retry": replace(base, recover=False),
        "verify": replace(base, verify=True),
    }

    def path(row):
        return [
            (s["action"], s["arguments"], s["observation"])
            for s in row["steps"][index:]
        ]

    results = {}
    cache = {}
    for name, policy in policies.items():
        # Different policy switches can affect later steps despite an identical first prompt.
        key = digest_json(asdict(policy))
        if key not in cache:
            cache[key] = roll(student, task, policy, prefix)
        row = cache[key]
        results[name] = {
            "policy": asdict(policy),
            "row": dict(row, assisted=True),
            "changed": path(row) != path(baseline),
            "verified_gain": int(row["verified"]) - int(baseline["verified"]),
            "invalid_delta": row["raw_invalid"] - baseline["raw_invalid"],
        }
    return results
