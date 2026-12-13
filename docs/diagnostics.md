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

Without this option the command returns the usual raw output. With it, JSON output adds `citation_ids_valid` and `reason`. A strict JSON object must contain a nonempty string or integer answer and a nonempty list of string citations. Every cited ID must have been visible in the final context. By default the check evaluates the raw reply. [Optional rendering](#replay-explicit-source-ids) uses the same generation. A visible citation alone does not establish factual support.

| Exit code | Meaning |
| --- | --- |
| 0 | All cited IDs were visible (`visible_ids`) |
| 1 | Student output failed (`malformed_response`, `missing_answer`, `missing_citations`, `invalid_citation` or `unknown_citation`) |
| 2 | Argument, configuration or runtime error |

In Python, pass the raw text and visible tuple returned by `answer` to `tensor_harness_lab.harness.check_citations(raw, visible)`. It returns the same reason string. The benchmark scoring contract is unchanged.

## Why the prompt stays unchanged

For [issue 32](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/32) we also compared two instructions on eight new, synthetic, short document questions. Both arms used the same local checkpoints as the [action study](action-study.md), a 512-token context, 80-token generation cap, no teacher and alternating order within each model. Four questions had a distractor. Exact requires the case-sensitive answer in a JSON object. Evidence requires the annotated source among nonempty visible citations. Verified requires both.

The reference instruction was `Return {"answer":"short value","citations":["source-id"]}. Use only string source IDs.` The alternative was `Return one JSON object with a short string answer and a citations array. Copy the supporting document ID exactly from its square brackets.`

| Model | Exact before → after | Exact losses | Evidence retained / lost / gained | Verified before → after | Verified losses | Tokens per verified before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 6 → 0 | 6 | 0 / 5 / 0 | 5 → 0 | 5 | 127.4 → undefined |
| Qwen3 1.7B | 3 → 4 | 0 | 1 / 5 / 1 | 3 → 2 | 2 | 228.7 → 397.5 |

Reject the alternative. Removing a literal placeholder while also changing the wording does not isolate the effect of the placeholder. This small development check supplies a counterexample to relying on exact answers alone. It gives no estimate of general citation quality.

## Check labeled evidence offline

A document can survive while its supporting sentence is lost to a token cap. For an evaluation with known answers, keep a label file beside your documents. This stricter mode uses the exact text retained for the last student call.

For example, save these two files and run the check against an active local checkpoint.

```sh
printf '%s\n' '{"log":"The locker code is R49.","note":"The door is blue."}' > documents.json
printf '%s\n' '{"answer":"R49","support":{"log":"The locker code is R49."}}' > label.json
thlab answer 'What is the locker code?' --model "$MODEL" \
  --checkpoints "$RUN/checkpoints" --documents documents.json --evidence label.json
```

Use either `--evidence` or `--check-citations`. The expected answer is a nonempty string. Supply one nonblank literal excerpt for each required source. The list of sources is exhaustive. All excerpts must appear in the original documents before the model loads. Keep labels and the raw command output private. The model receives the documents and question only, without the label file or any grading feedback.

By default the command grades the original response and returns `evidence_matched` and `reason`. Exit 0 requires `matched_evidence`. Exit 1 includes the existing citation failures and these additional cases.

| Reason | Meaning |
|---|---|
| `wrong_answer` | Different answer after trimming surrounding whitespace and converting an integer to text. Comparison is case sensitive. |
| `duplicate_citation` | The same ID was cited twice. |
| `missing_support` | At least one required source was omitted. |
| `extra_citation` | A visible source outside the label was cited. |
| `missing_excerpt` | The right ID was cited but the retained text lacks the complete annotated excerpt. |

A malformed label or unknown original excerpt exits 2. A match establishes agreement with the local annotations. It cannot establish that a source is true, that it logically entails a claim, or that the model used it. Compaction that paraphrases an excerpt can fail this literal test. The original benchmark, ReAct grading and unflagged answers retain their existing semantics.

## Replay explicit source IDs

Use `--render-citations` alongside `--evidence` or `--check-citations` to grade a separate rendering of the same reply. For example, with the label and documents above, run

```sh
thlab answer 'What is the locker code?' --model "$MODEL" \
  --checkpoints "$RUN/checkpoints" --documents documents.json \
  --evidence label.json --render-citations
```

The JSON result keeps `raw` and adds `raw_reason` and `rendered`. With this option, `reason`, the pass flag and the exit status describe the rendered reply. Use `raw_reason` for the student's original performance. Omit the option to keep raw-only grading. No additional model call occurs.

Here is a minimal offline reproduction for [#49](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/49).

```python
from tensor_harness_lab.citation_format import render_citations
from tensor_harness_lab.harness import EvidenceLabel

context = {"log": "Metal: tin."}
label = EvidenceLabel("tin", {"log": "Metal: tin."})
raw = '```json\n{"answer":"tin","citations":[{"source_id":"log","source":"Metal: tin."}]}\n```'
assert label.check(raw, context) == "malformed_response"
rendered = render_citations(raw, context)
assert label.check(rendered, context) == "matched_evidence"
```

Pass the retained context from [answer_with_context](sdk.md#local-evidence-labels). The renderer accepts a single complete JSON object with just `answer` and `citations`, optionally in a plain or JSON Markdown fence. Use either a list of unique visible ID strings or a list of objects with an explicit `source_id` string. An optional `source` or `source_text` must be a literal excerpt of that ID's retained text. The renderer preserves the answer and citation order and drops verified quote fields from the separate rendering. It leaves already valid replies and ambiguous, truncated or unsupported forms untouched. It cannot infer IDs, choose the right sources or correct wrong answers.

See the [locked comparison](../research/citation-results.md) for raw and rendered scores. Keep private outputs local.

## Report the diagnosis without response text

Use `--diagnostics-only` with `--check-citations` or `--evidence`. With the local files above, try

```sh
thlab answer 'What is the locker code?' --model "$MODEL" \
  --checkpoints "$RUN/checkpoints" --documents documents.json \
  --evidence label.json --render-citations --diagnostics-only
```

The JSON output contains the same pass flag and `reason`, token and timing measurements, and a `diagnosis`. It omits the original and rendered responses, source IDs and context decisions. A rejected answer still exits 1. Input errors still exit 2. Keep inputs, shell history and stderr private. A status code or timing can still reveal information about a workload.

- `fenced_object` means a complete JSON object in a recognized Markdown fence failed the strict response check. It may also have invalid or missing citations. When using the renderer, `raw_reason` preserves the earlier grade and `citation_rendered` says whether serialization changed.
- `unparsed_at_cap` and `unparsed_below_cap` distinguish responses that failed strict object parsing at and below the generation limit. A limit hit **does not prove truncation**. The MLX adapter re-encodes text to estimate output tokens.
- `response_too_long` means the existing parser size bound was exceeded. Other diagnoses use the existing reason, including `missing_citations`, `unknown_citation` and, with a label, `wrong_answer`.

The cap check compares `final_output_tokens` with `generation_cap`. Earlier context calls count toward the total in `telemetry.output`, so that total alone cannot establish a cap hit. Python callers can use `answer_with_context(..., include_final_tokens=True)` to request the last count as `usage["final_output_tokens"]`. No extra generation is needed.
