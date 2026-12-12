# Local diagnostics and citation checks

Start with `thlab doctor` for the offline demo and rollback test. Add `--json` to automate any doctor check. Exit 0 means the selected checks passed. Exit 2 indicates an error.

## Before allocating model memory

```sh
thlab doctor --inspect-model "$MODEL"
thlab doctor --inspect-model "$MODEL" --checkpoints "$RUN/checkpoints" --json
```

The first command checks local text-model metadata, tokenizer and shard presence. It reports the declared precision and context limit. Metadata inspection skips the demo, MLX loading and generation. It cannot verify that tensor contents are valid, editable or small enough to run. Treat packed weights as inference-only. Available disk space refers to the working directory. Physical memory, where detectable, is the host total and may exceed available or container memory.

Adding `--checkpoints` verifies the active manifest and payload hashes, streams the snapshot files through the adapter's fingerprint algorithm and checks the harness budget against the model context limit. This can read several gigabytes. Supply `--thinking` only if the overlay was built with thinking enabled. For a mismatch restore the original snapshot, tokenizer and thinking setting. Never edit a manifest to force a match.

To exercise actual loading on native Apple Silicon with the MLX extra, use `thlab doctor --model "$MODEL"`. It limits the MLX allocator to 8 GiB and requests up to eight tokens. Treat model quality as a separate evaluation.

## Require visible citation IDs

```sh
thlab answer 'Which color is recorded?' --model "$MODEL" \
  --checkpoints "$RUN/checkpoints" --documents documents.json --check-citations
```

Without this option the command returns the usual raw output. With it, JSON output adds `citation_ids_valid` and `reason`. A strict JSON object must contain a nonempty string or integer answer and a nonempty list of string citations. Every cited ID must have been visible in the final context. No output is repaired and no extra generation occurs. A visible citation alone does not establish factual support.

| Exit code | Meaning |
| --- | --- |
| 0 | All cited IDs were visible (`visible_ids`) |
| 1 | Student output failed (`malformed_response`, `missing_answer`, `missing_citations`, `invalid_citation` or `unknown_citation`) |
| 2 | Argument, configuration or runtime error |

In Python, pass the raw text and visible tuple returned by `answer` to `tensor_harness_lab.harness.check_citations(raw, visible)`. It returns the same reason string. The benchmark scoring contract is unchanged.
