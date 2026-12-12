# Verified compatibility

| Model or backend | Text inference | Dense tensor edit | Activation probe | Verification |
| --- | --- | --- | --- | --- |
| Deterministic fixture, NumPy | Yes | Yes | Yes | Core suite covers operation limits, regression rejection, interrupted-run resume, export and rollback |
| Qwen2.5-1.5B-Instruct, BF16 Apple MLX | Ran | Round-tripped one native value | Layer-7 MLP input and output | Local snapshot, 8,960 input and 1,536 output dimensions. The two fixture responses yielded zero exact answers under strict grading. |
| Qwen3-1.7B MLX 4-bit | Ran | Unsupported | Unverified | Local snapshot, verified checkpoint reload and student-only CLI generation. In the 1.2.1 check both reference and reload scored one exact and zero grounded out of two. |
| Custom Python adapter | Protocol | Adapter-specific | Adapter-specific | Review its serializer, validation, telemetry and resource limits in the host application |

The current MLX loader accepts builtin text-only Qwen2 and Qwen3 architectures. Other individual checkpoints, packed-weight mutation, vision and video models, PyTorch and Transformers backends are outside the verified matrix. Transformers is a transitive MLX dependency. Local file and local MLX are the builtin teacher options. The actual effectiveness of a teacher depends on the model and development workload.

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

The [SDK contract](sdk.md) explains cache ownership. CPU-only tests cover custom adapter overruns, cancellation, deadline errors, cache invalidation, packed edit refusal, overflow and changed tokenizer, template or weights. A second inference backend remains unverified.
