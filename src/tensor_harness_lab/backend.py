"""Text adapter contract and local reference backends."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from sys import float_info
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np

from .storage import read_json


@dataclass(frozen=True)
class Generation:
    text: str
    output_tokens: int
    seconds: float
    peak_gib: float | None = None
    processed_tokens: int | None = None


class TensorSnapshot(Protocol):
    @property
    def shape(self) -> Sequence[int]: ...


class TextStudent(Protocol):
    """Only the text operations needed by answer()."""

    @property
    def context_limit(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: Sequence[int]) -> str: ...
    def prompt(self, system: str, user: str) -> list[int]: ...
    def generate(self, tokens: list[int], cap: int) -> Generation: ...


def generate_checked(student: TextStudent, tokens: list[int], cap: int) -> Generation:
    """Reject adapter contract violations before interpreting a response."""
    generated = student.generate(tokens, cap)
    if not isinstance(generated, Generation):
        raise TypeError("Student adapter must return a Generation")
    if not isinstance(generated.text, str):
        raise TypeError("Invalid student generation text")
    counts = [("output_tokens", generated.output_tokens)]
    if generated.processed_tokens is not None:
        counts.append(("processed_tokens", generated.processed_tokens))
    for field, count in counts:
        if type(count) is not int or count < 0:
            raise ValueError(f"Invalid student generation telemetry for {field}")
    if generated.output_tokens > cap:
        raise ValueError("Student adapter exceeded generation cap")
    measurements = [("seconds", generated.seconds)]
    if generated.peak_gib is not None:
        measurements.append(("peak_gib", generated.peak_gib))
    for field, measurement in measurements:
        if (
            type(measurement) not in (int, float)
            or not 0 <= measurement <= float_info.max
        ):
            raise ValueError(f"Invalid student generation telemetry for {field}")
    return generated


class Student(TextStudent, Protocol):
    """Extended student contract for verified checkpoints and weight studies."""

    def tensor(self, name: str) -> np.ndarray: ...
    def store_tensor(self, name: str, value: np.ndarray) -> dict[str, Any]: ...
    def restore_tensor(self, name: str, snapshot: object) -> None: ...
    def snapshot_tensor(self, name: str) -> TensorSnapshot: ...
    def activation(
        self, module: str, tokens: list[int]
    ) -> tuple[np.ndarray, np.ndarray]: ...
    def fingerprint(self) -> str: ...


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def array_digest(value: np.ndarray) -> str:
    import numpy as np

    h = hashlib.sha256(f"{value.dtype}:{value.shape}:".encode())
    h.update(np.ascontiguousarray(value).data.cast("B"))
    return h.hexdigest()


def _mlx_model_config(directory: Path) -> tuple[str, int]:
    config = read_json(directory / "config.json", 1024 * 1024)
    if (
        not isinstance(config, dict)
        or "model_file" in config
        or "vision_config" in config
        or "text_config" in config
        or config.get("model_type") not in ("qwen2", "qwen3")
    ):
        raise ValueError("Expected a built-in text-only Qwen2 or Qwen3 model")
    context_limit = config.get("max_position_embeddings", 4096)
    if type(context_limit) is not int or not 32 <= context_limit <= 2_000_000:
        raise ValueError("Invalid model context limit")
    return config["model_type"], context_limit


def inspect_mlx_snapshot(directory: Path) -> dict[str, str | int]:
    """Check local model metadata and component files without loading MLX."""
    architecture, context_limit = _mlx_model_config(directory)
    weights = {}
    for path in directory.glob("model*.safetensors"):
        if not path.is_file():
            raise ValueError(f"Missing or non-regular safetensors file: {path.name!a}")
        weights[path.name] = path.stat().st_size
    if not weights or 0 in weights.values():
        raise ValueError("Expected nonempty model*.safetensors files")
    index = directory / "model.safetensors.index.json"
    if index.exists() or index.is_symlink():
        contents = read_json(index, 16 * 1024 * 1024)
        mapping = contents.get("weight_map") if isinstance(contents, dict) else None
        if (
            not isinstance(mapping, dict)
            or not mapping
            or any(not isinstance(name, str) for name in mapping.values())
        ):
            raise ValueError("Invalid safetensors shard index")
        missing = set(mapping.values()) - weights.keys()
        if missing:
            raise ValueError(f"Missing local safetensors shard: {min(missing)!a}")
    tokenizer = directory / "tokenizer.json"
    components = (
        (tokenizer,)
        if tokenizer.exists() or tokenizer.is_symlink()
        else (directory / "vocab.json", directory / "merges.txt")
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in components):
        raise ValueError(
            "Expected nonempty tokenizer.json or vocab.json and merges.txt"
        )
    return {
        "architecture": architecture,
        "context_limit": context_limit,
        "weight_files": len(weights),
        "weight_bytes": sum(weights.values()),
    }


def snapshot_fingerprint(
    directory: Path, architecture: str, *, thinking: bool = False
) -> str:
    """Stream snapshot files using the same identity as a loaded MLX student."""
    h = hashlib.sha256(f"mlx-lm:thinking={thinking}\n".encode())
    if architecture == "qwen3" and not thinking:
        # Do not reuse caches or overlays from the old silent thinking mode.
        h.update(b"qwen3-nonthinking-v2\n")
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in {
            ".json",
            ".safetensors",
            ".txt",
            ".model",
            ".tiktoken",
            ".jinja",
        }:
            h.update(f"{path.name}:{file_digest(path)}\n".encode())
    return h.hexdigest()


class MLXStudent:
    """Local MLX-LM text snapshot. Dense matrix edits preserve native dtype."""

    def __init__(
        self, directory: Path, *, thinking: bool = False, memory_mib: int | None = None
    ):
        self.directory = directory.resolve(strict=True)
        metadata = inspect_mlx_snapshot(self.directory)
        self.architecture = str(metadata["architecture"])
        self.context_limit = int(metadata["context_limit"])
        if type(thinking) is not bool:
            raise ValueError("thinking must be a boolean")
        if memory_mib is not None and (
            type(memory_mib) is not int or not 512 <= memory_mib <= 262144
        ):
            raise ValueError("memory_mib must be between 512 and 262144")
        import mlx.core as mx
        from mlx_lm import load

        self.thinking = thinking
        self.mx = mx
        self.memory_mib = memory_mib
        with self._memory_budget():
            loaded = load(
                str(self.directory), tokenizer_config={"trust_remote_code": False}
            )
            self.model, self.tokenizer = loaded[:2]
            self.model.eval()
        self._fingerprint: str | None = None

    @contextmanager
    def _memory_budget(self) -> Iterator[None]:
        prior = (
            self.mx.set_memory_limit(self.memory_mib * 2**20)
            if self.memory_mib is not None
            else None
        )
        try:
            yield
        finally:
            if prior is not None:
                self.mx.set_memory_limit(prior)

    def fingerprint(self, *, refresh: bool = False) -> str:
        if self._fingerprint is None or refresh:
            self._fingerprint = snapshot_fingerprint(
                self.directory, self.architecture, thinking=self.thinking
            )
        return self._fingerprint

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens):
        return self.tokenizer.decode(list(tokens))

    def prompt(self, system, user):
        tokens = list(
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.thinking,
            )
        )

        # Older Qwen3 snapshots accept enable_thinking but ignore it. Only
        # complete the bare assistant header, never modify generated content.
        if (
            self.architecture == "qwen3"
            and not self.thinking
            and self.decode(tokens[-32:]).endswith("<|im_start|>assistant\n")
        ):
            tokens.extend(self.encode("<think>\n\n</think>\n\n"))
        return tokens

    def generate(self, tokens, cap):
        import time

        from mlx_lm import generate

        self.mx.reset_peak_memory()
        start = time.perf_counter()
        with self._memory_budget():
            raw = generate(
                self.model, self.tokenizer, prompt=tokens, max_tokens=cap, verbose=False
            )
        return Generation(
            raw,
            len(self.encode(raw)),
            time.perf_counter() - start,
            self.mx.get_peak_memory() / 2**30,
        )

    def _parent(self, path):
        parent_path, _, terminal = path.rpartition(".")
        if not parent_path:
            return self.model, terminal
        return dict(self.model.named_modules())[parent_path], terminal

    def snapshot_tensor(self, name):
        parent, attr = self._parent(name)
        value = getattr(parent, attr, None)
        if getattr(value, "ndim", None) != 2 or getattr(value, "dtype", None) not in (
            self.mx.bfloat16,
            self.mx.float16,
            self.mx.float32,
        ):
            raise ValueError(f"{name} must be a dense floating-point matrix")
        return value

    def restore_tensor(self, name, snapshot):
        parent, attr = self._parent(name)
        setattr(parent, attr, snapshot)

    def tensor(self, name):
        import numpy as np

        return np.array(self.snapshot_tensor(name).astype(self.mx.float32))

    def store_tensor(self, name, value):
        import numpy as np

        original = self.snapshot_tensor(name)
        if tuple(original.shape) != tuple(value.shape) or not np.isfinite(value).all():
            raise ValueError("Invalid replacement tensor")
        replacement = self.mx.array(value).astype(original.dtype)
        self.mx.eval(replacement)
        before = np.array(original.astype(self.mx.float32))
        rounded = np.array(replacement.astype(self.mx.float32))
        if not np.isfinite(rounded).all():
            raise ValueError("Replacement overflow in stored precision")
        self.restore_tensor(name, replacement)
        return {
            "dtype": str(replacement.dtype),
            "changed": int(np.count_nonzero(rounded != before)),
            "frobenius": float(np.linalg.norm(rounded - before)),
            "digest": array_digest(rounded),
        }

    def activation(self, module, tokens):
        import numpy as np
        from mlx import nn

        mx = self.mx
        original = dict(self.model.named_modules())[module]
        path, _, slot = module.rpartition(".")
        owner = dict(self.model.named_modules())[path] if path else self.model

        class Tap(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def __call__(self, value):
                result = self.base(value)
                self.captured = (
                    value[0, -1].astype(mx.float32),
                    result[0, -1].astype(mx.float32),
                )
                return result

        if not slot or slot.isdecimal():
            raise ValueError("Select a named projection submodule")
        tap = Tap(original)
        setattr(owner, slot, tap)
        try:
            with self._memory_budget():
                self.model(mx.array([tokens]))
                mx.eval(*tap.captured)
                return tuple(np.array(v) for v in tap.captured)
        finally:
            setattr(owner, slot, original)

    def logits(self, tokens: list[int]) -> np.ndarray:
        """One uncached final-position distribution, with the generation memory cap."""
        import numpy as np

        with self._memory_budget():
            logits = self.model(self.mx.array([tokens]))[0, -1]
            return np.array(logits.astype(self.mx.float32))

    def parameter_count(self) -> int:
        from mlx.utils import tree_flatten

        parameters: dict[str, Any] = {}
        tree_flatten(self.model.parameters(), destination=parameters)
        return sum(int(p.size) for p in parameters.values())

    def patched_logits(
        self, tokens: list[int], module: str, replacement: np.ndarray
    ) -> np.ndarray:
        """Replace only the final projection output for one diagnostic forward pass."""
        import numpy as np
        from mlx import nn

        owner, slot = self._parent(module)
        original = getattr(owner, slot)
        mx = self.mx
        if not slot or slot.isdecimal() or not np.isfinite(replacement).all():
            raise ValueError("Invalid activation patch")

        class Patch(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def __call__(self, value):
                result = self.base(value)
                if result.shape[-1:] != replacement.shape:
                    raise ValueError("Incompatible activation")
                final = mx.array(replacement).astype(result.dtype)[None, None, :]
                return mx.concatenate([result[:, :-1], final], axis=1)

        setattr(owner, slot, Patch(original))
        try:
            return self.logits(tokens)
        finally:
            setattr(owner, slot, original)
