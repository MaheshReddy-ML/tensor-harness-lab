"""Experimental CPU adapter for trusted, local dense Qwen2.5 snapshots."""

from __future__ import annotations

import hashlib
import platform
import re
import time
from collections.abc import Sequence
from pathlib import Path
from sys import float_info
from threading import Event
from typing import TYPE_CHECKING, Any

from tensor_harness_lab.backend import Generation, array_digest, file_digest
from tensor_harness_lab.storage import read_json

if TYPE_CHECKING:
    import numpy as np

_CONFIG = {
    "model_type": "qwen2",
    "max_position_embeddings": 32768,
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "architectures": ["Qwen2ForCausalLM"],
    "tie_word_embeddings": True,
}


_LARGE_CONFIG = _CONFIG | {
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
}


def _validate(directory: Path, profile: str = "0.5B") -> None:
    if profile not in ("0.5B", "1.5B"):
        raise ValueError("Expected CPU profile 0.5B or 1.5B")
    large = profile == "1.5B"
    expected = _LARGE_CONFIG if large else _CONFIG
    config = read_json(directory / "config.json", 1024 * 1024)
    if (
        not isinstance(config, dict)
        or any(
            type(config.get(k)) is not type(v) or config[k] != v
            for k, v in expected.items()
        )
        or {"auto_map", "quantization_config", "vision_config", "text_config"}
        & config.keys()
    ):
        raise ValueError(f"Expected dense Qwen2.5-{profile} configuration")
    weights = directory / "model.safetensors"
    if (
        list(directory.glob("*.safetensors")) != [weights]
        or (directory / "model.safetensors.index.json").exists()
        or (directory / "adapter_config.json").exists()
        or (directory / "chat_templates").exists()
        or any(directory.glob("*.bin"))
        or not weights.is_file()
        or not 0 < weights.stat().st_size <= (3_200_000_000 if large else 1_200_000_000)
        or not all(
            (directory / k).is_file()
            for k in ("tokenizer.json", "tokenizer_config.json")
        )
    ):
        raise ValueError("Expected a single local BF16 safetensors file and tokenizer")

    if large:
        # The larger memory allowance belongs to exactly one reviewed snapshot.
        manifest = Path(__file__).with_name("qwen2.5-1.5b.sha256")
        pins = {
            name: sha
            for sha, name in (
                line.split()
                for line in manifest.read_text(encoding="ascii").splitlines()
            )
        }
        inputs = {
            p.name
            for p in directory.iterdir()
            if p.suffix in {".json", ".txt", ".jinja", ".safetensors", ".model"}
        }
        if (
            len(pins) != 7
            or inputs != pins.keys()
            or any(
                not (directory / name).is_file() or file_digest(directory / name) != sha
                for name, sha in pins.items()
            )
        ):
            raise ValueError("Use all seven files from the pinned 1.5B snapshot")


class TorchCPUStudent:
    """Use one instance per serial worker. Cancellation is cooperative between forwards."""

    context_limit = 2048

    def __init__(
        self,
        directory: Path,
        *,
        profile: str = "0.5B",
        timeout: float = 60.0,
        cancel: Event | None = None,
    ):
        if type(timeout) not in (int, float) or not 0 < timeout <= float_info.max:
            raise ValueError("Expected a finite positive timeout")
        self.directory = directory.resolve(strict=True)
        _validate(self.directory, profile)
        try:
            import tokenizers
            import torch
            import transformers
            from safetensors import safe_open
            from transformers import AutoTokenizer, Qwen2ForCausalLM
        except ImportError as exc:
            raise ImportError(
                "See docs/compatibility.md for the isolated torch CPU installation"
            ) from exc
        if transformers.__version__ != "5.26.0":
            raise ValueError(
                "The experimental CPU adapter requires transformers==5.26.0"
            )
        with safe_open(
            str(self.directory / "model.safetensors"), framework="pt", device="cpu"
        ) as weights:
            keys = weights.keys()
            if not keys or any(
                weights.get_slice(k).get_dtype() != "BF16" for k in keys
            ):
                raise ValueError("Expected BF16 model weights")

        self.timeout = timeout
        self.cancel = cancel
        self._threads = torch.get_num_threads()
        self._runtime = (
            f"torch-cpu-v1:{torch.__version__}:{transformers.__version__}:"
            f"{tokenizers.__version__}:float32:{self._threads}:{platform.machine()}"
        )
        self._fingerprint: str | None = None
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.directory), local_files_only=True, trust_remote_code=False
        )
        self.model, info = Qwen2ForCausalLM.from_pretrained(
            str(self.directory),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            output_loading_info=True,
        )
        if any(info.values()) or any(
            p.device.type != "cpu" or p.dtype != torch.float32
            for p in self.model.parameters()
        ):
            raise ValueError("Expected a complete CPU float32 model")
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self._stop = set(eos if isinstance(eos, list) else [eos])
        self._stop.add(self.tokenizer.eos_token_id)
        if self._stop != {151643, 151645} or not self.tokenizer.chat_template:
            raise ValueError("Expected the Qwen2.5-Instruct stop IDs and chat template")

    def fingerprint(self, *, refresh: bool = False) -> str:
        if refresh or self._fingerprint is None:
            h = hashlib.sha256(self._runtime.encode())
            for p in sorted(self.directory.iterdir()):
                if p.is_file() and p.suffix in {
                    ".json",
                    ".txt",
                    ".jinja",
                    ".safetensors",
                    ".model",
                }:
                    h.update(f"{p.name}:{file_digest(p)}\n".encode())
            self._fingerprint = h.hexdigest()
        return self._fingerprint

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: Sequence[int]) -> str:
        text = self.tokenizer.decode(list(tokens), clean_up_tokenization_spaces=False)
        if not isinstance(text, str):
            raise TypeError("Expected a single decoded text")
        return text

    def prompt(self, system: str, user: str) -> list[int]:
        return list(
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        )

    def _inputs(self, tokens: list[int], cap: int):
        import torch

        if torch.get_num_threads() != self._threads:
            raise ValueError("CPU thread count changed since model load")
        if (
            not tokens
            or len(tokens) + cap > self.context_limit
            or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
        ):
            raise ValueError("Invalid CPU input or context budget")
        return torch.tensor([tokens], device="cpu", dtype=torch.long)

    def _check(self, start: float) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError("CPU generation cancelled")
        if time.perf_counter() - start >= self.timeout:
            raise TimeoutError("CPU generation exceeded timeout")

    def generate(self, tokens: list[int], cap: int) -> Generation:
        import torch

        if type(cap) is not int or cap <= 0:
            raise ValueError("Expected a positive token cap")
        start = time.perf_counter()
        ids = self._inputs(tokens, cap)
        output = []
        cache = None
        with torch.inference_mode():
            for _ in range(cap):
                self._check(start)
                result = self.model(
                    input_ids=ids, use_cache=True, cache=cache, logits_to_keep=1
                )
                self._check(start)
                cache = result.cache
                ids = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                token = int(ids.item())
                output.append(token)
                if token in self._stop:
                    break
        visible = output[:-1] if output[-1] in self._stop else output
        text = self.decode(visible)
        self._check(start)
        return Generation(
            text,
            len(output),
            time.perf_counter() - start,
            processed_tokens=len(tokens) + len(output) - 1,
        )

    def _parameter(self, name: str):
        layer = re.fullmatch(
            r"model\.layers\.([0-9]|[12][0-9])\.mlp\.down_proj\.weight", name
        )
        if not layer or int(layer[1]) >= self.model.config.num_hidden_layers:
            raise ValueError("Expected a supported dense down projection")
        return self.model.get_parameter(name)

    def snapshot_tensor(self, name: str) -> Any:
        return self._parameter(name).detach().clone()

    def tensor(self, name: str) -> np.ndarray:
        return self.snapshot_tensor(name).numpy()

    def restore_tensor(self, name, snapshot):
        import torch

        p = self._parameter(name)
        if (
            not isinstance(snapshot, torch.Tensor)
            or snapshot.device != p.device
            or snapshot.dtype != p.dtype
            or snapshot.shape != p.shape
            or not torch.isfinite(snapshot).all()
        ):
            raise ValueError("Invalid CPU snapshot")
        with torch.no_grad():
            p.copy_(snapshot)

    def store_tensor(self, name: str, value: np.ndarray) -> dict[str, Any]:
        import numpy as np
        import torch

        before = self.tensor(name)
        if (
            value.dtype != before.dtype
            or value.shape != before.shape
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid CPU replacement tensor")
        self.restore_tensor(name, torch.from_numpy(value.copy()))
        return {
            "dtype": "torch.float32",
            "changed": int(np.count_nonzero(value != before)),
            "frobenius": float(np.linalg.norm(value - before)),
            "digest": array_digest(value),
        }

    def activation(
        self, module: str, tokens: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        self._parameter(module + ".weight")
        ids = self._inputs(tokens, 0)
        captured: list[tuple[np.ndarray, np.ndarray]] = []

        def capture(_layer, args, result):
            captured.append(
                (args[0][0, -1].numpy().copy(), result[0, -1].numpy().copy())
            )

        hook = self.model.get_submodule(module).register_forward_hook(capture)
        try:
            with torch.inference_mode():
                self.model(input_ids=ids, use_cache=False, logits_to_keep=1)
            return captured[0]
        finally:
            hook.remove()
