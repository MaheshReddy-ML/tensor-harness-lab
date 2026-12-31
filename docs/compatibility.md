# Verified compatibility

| Model or backend | Text inference | Dense tensor edit | Activation probe | Verification |
| --- | --- | --- | --- | --- |
| Deterministic fixture, NumPy | Yes | Yes | Yes | Core suite covers operation limits, regression rejection, interrupted-run resume, export and rollback |
| Qwen2.5-1.5B-Instruct, BF16 Apple MLX | Ran | Round-tripped one native value | Layer-7 MLP input and output | Local snapshot, 8,960 input and 1,536 output dimensions. The two fixture responses yielded zero exact answers under strict grading. |
| Qwen3-1.7B MLX 4-bit | Ran | Unsupported | Unverified | Local snapshot, verified checkpoint reload and student-only CLI generation. In the 1.2.1 check both reference and reload scored one exact and zero grounded out of two. |
| Qwen2.5-0.5B-Instruct, PyTorch CPU | SDK only | One float32 value | Layer-7 MLP input and output | [Local macOS arm64](#experimental-cpu-adapter) and [Linux x86-64](#linux-cpu-conformance) |
| Qwen2.5-1.5B-Instruct, PyTorch CPU | SDK only, explicit profile | One float32 value | Layer-7 MLP input and output | [Pinned checkpoint checks](#larger-cpu-profile) |
| Custom Python adapter | Protocol | Adapter-specific | Adapter-specific | Review its serializer, validation, telemetry and resource limits in the host application |

The current MLX loader accepts builtin text-only Qwen2 and Qwen3 architectures. Other individual checkpoints, packed-weight mutation, vision and video models and other PyTorch backends are outside the verified matrix. Transformers is a transitive MLX dependency. Local file and local MLX are the builtin teacher options. The actual effectiveness of a teacher depends on the model and development workload.

```sh
python examples/mlx_smoke.py "$MODEL" --out "$(mktemp -d)/smoke"
python examples/mlx_smoke.py "$DENSE_MODEL" --tensor model.layers.7.mlp.down_proj.weight --out "$(mktemp -d)/dense"
```

## Adapter release checks

On native Apple Silicon with the MLX extra and a known dense and packed snapshot, run the dense command above and this check against the packed snapshot.

```sh
python examples/mlx_smoke.py "$PACKED_MODEL" --packed-tensor model.layers.7.mlp.down_proj.weight --out "$(mktemp -d)/packed"
```

The check verifies that the selected packed projection exists and cannot be edited. Both runs check Unicode tokenization, an eight-token generation bound, matching greedy output after the trial, and a refreshed snapshot fingerprint. The dense run checks a one-value native edit, exact restoration and rollback. A successful round trip is an implementation check. Read the separate accuracy and evidence scores for the two fixture cases.

The [SDK contract](sdk.md) explains cache ownership. CPU-only tests cover custom adapter overruns, cancellation, deadline errors, cache invalidation, packed edit refusal, overflow and changed tokenizer, template or weights.

## Linux CPU conformance

The README badge follows the [latest CPU check on a QA push](https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/workflows/torch-cpu.yml?query=branch%3AQA+event%3Apush).
Open that run and check both profile jobs against the revision you intend
to use. An unrelated change can advance QA without triggering a new CPU
run. The badge covers adapter behavior. Task quality needs a separate study.

The [dedicated workflow](../.github/workflows/torch-cpu.yml) tests an installed wheel with Python 3.12, CPU-only PyTorch and the two dense Qwen2.5-Instruct snapshots on separate Linux x86-64 runners. It runs on relevant changes in same-repository development pull requests, when those files reach QA and on manual dispatch. The jobs download about 1 GB and 3 GB of public model files respectively. Each checks seven hashes before offline inference ([0.5B](../.github/qwen2.5-0.5b.sha256), [1.5B](../src/tensor_harness_lab/qwen2.5-1.5b.sha256)). Ordinary core installs and tests do not download any model.

The [first verified Linux run](https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/runs/49103258929) passed using float32 and reported 3,354.4 MiB peak process RSS. The equivalent repeat on macOS arm64 reported 3,286.3 MiB. These are single observations including model memory, with different numerical runtimes.

The smoke test checks token accounting including the stop token, context limits, cancellation, deadline handling, activations, an edit, overlay loading, exact restoration and rollback. Checkpoint fingerprints include architecture and numerical runtime settings. Start a new checkpoint store when moving between CPU architectures. A successful smoke run establishes adapter conformance on that runner. It makes no accuracy or speed claim.

## Experimental CPU adapter

Use the SDK in a separate environment from MLX. The standard install still needs only NumPy. The CLI model path continues to select MLX. The default profile targets a trusted local Qwen2.5-0.5B-Instruct directory with one BF16 `model.safetensors` file and the complete original tokenizer. It disables remote code and downloads. Use an immutable snapshot and review its provenance before loading it.

From a checkout that contains the adapter, set `CPU_MODEL` to the local directory and run the conformance check.

```sh
work="$(mktemp -d)"
python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install . 'torch==2.14.0' 'transformers==5.26.0'
HF_HUB_OFFLINE=1 "$work/venv/bin/python" examples/torch_cpu_smoke.py "$CPU_MODEL"
```

```python
import os
from pathlib import Path
from threading import Event

from tensor_harness_lab import Harness, answer
from tensor_harness_lab.torch_cpu import TorchCPUStudent

cancel = Event()
student = TorchCPUStudent(Path(os.environ["CPU_MODEL"]), timeout=60, cancel=cancel)
raw, visible, decisions, usage = answer(
    student, Harness(), "Which color?", {"log": "The color is blue."}
)
```

- Serialize access. Each generation owns its cache. Set the event from another thread to stop generation, then clear it before reuse. A deadline or cancellation raises an exception without returning a partial answer. Checks run around each forward pass. They cannot interrupt model loading or an individual native operation. Use a supervised process for hard limits.
- The prompt and output together are limited to 2,048 tokens. Greedy decoding counts generated stop tokens against the cap and omits them from displayed text. Processed tokens count the initial prompt and the subsequent one-token forwards. Thread count must stay fixed after construction. Fingerprints distinguish this runtime from MLX.
- Only dense `model.layers.N.mlp.down_proj.weight` matrices are editable. They run in float32. Unsupported projections, packed models, shards and auxiliary adapters are outside this check. The adapter is experimental and has no optimizer or model-quality qualification.
- Local evidence used an Apple M5 CPU, macOS arm64, Python 3.12.12, four threads and revision `7ae557604adf67be50417f59c2c2f167def9a775`. The probe observed 3,250 MiB peak process RSS in one run, including loading and tensor copies. That is neither a memory limit nor a sizing guarantee. Other platforms, builds and model sizes need separate qualification.
- The probe checks Unicode tokenization, stop accounting, overflow, cancellation during a call and deadlines. It observes the layer-7 activation change after a one-value edit, checks exact restoration on interruption, reloads a checkpoint and verifies rollback, repeat output and the refreshed fingerprint.

### Larger CPU profile

Choose `profile="1.5B"` explicitly for the [pinned Qwen2.5-1.5B-Instruct
revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
Use the same isolated CPU environment and a separate checkpoint directory.
The SDK verifies the [seven input files](../src/tensor_harness_lab/qwen2.5-1.5b.sha256)
before loading the larger model. It rejects a mismatched profile, additional
tokenizer inputs or changed bytes. A default invocation still expects 0.5B.
Core installation and CLI inference are unchanged.

```python
from pathlib import Path
from tensor_harness_lab.torch_cpu import TorchCPUStudent

student = TorchCPUStudent(Path("/local/path/to/1.5B"), profile="1.5B")
```

Run these in separate processes to release one model before loading the other.

```sh
HF_HUB_OFFLINE=1 "$work/venv/bin/python" examples/torch_cpu_smoke.py "$CPU_MODEL"
HF_HUB_OFFLINE=1 "$work/venv/bin/python" examples/torch_cpu_smoke.py "$LARGE_MODEL" --profile 1.5B
```

The installed wheel on macOS arm64, Python 3.12.12, PyTorch 2.14.0 and four
threads produced the following observations. Times measure the same greedy
arithmetic prompt before and after rollback. They include the generated stop
token in the count. The two answers and the separate text fixture were
repeatable within each profile.

| Profile | Layers | Checked projection | Peak RSS / ceiling (MiB) | Seconds before / after | Output tokens |
|---|---:|---:|---:|---:|---:|
| 0.5B | 24 | 896 × 4,864 | 3,048.9 / 5,120 | 0.0753 / 0.0741 | 2 |
| 1.5B | 28 | 1,536 × 8,960 | 6,460.7 / 11,264 | 1.4088 / 6.4375 | 8 |

The [Linux x86-64 run on the same revisions](https://github.com/MaheshReddy-ML/tensor-harness-lab/actions/runs/52772237602)
verified all fourteen input hashes across the two jobs. Both profiles passed
activation capture, cancellation, deadline handling and rollback. The output
digest and stop-inclusive token count matched macOS for each profile.
The base fingerprints differed, so keep the checkpoint stores separate.

| Linux profile | Peak RSS / ceiling (MiB) | Seconds before / after | Output tokens |
|---|---:|---:|---:|
| 0.5B | 3,354.9 / 5,120 | 0.3775 / 0.3431 | 2 |
| 1.5B | 9,363.8 / 11,264 | 3.1559 / 3.0083 | 8 |

The smoke check rejects measured generations over 60 seconds and peak RSS
at or above each ceiling. These are observed process peaks, not hard memory
limits. The variation in the macOS 1.5B measurements illustrates why these checks
do not establish a speed comparison. A round trip qualifies only the listed
snapshot and runtime for further experiments. Independent task quality and
cross-architecture numerical equivalence remain open.
