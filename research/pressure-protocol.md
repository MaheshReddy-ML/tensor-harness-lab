# Can guided compaction help on annotated reading questions?

The [first pilot](rsi-results.md) changed no final test prompts. A
[development check](probe-results.md) found that input changes were possible
on crowded synthetic tasks. Check that the intervention reaches the student
on different material. Then compare the same bounded searches, with the
model, controls and evaluator held fixed.

## Freeze before decoding

Use the [input, runtime and code lock](pressure-lock.json) for three distinct
sets of 52 questions, assigned to seeds 101, 211 and 307. The selector reads
local files and verifies their hashes. Use the [earlier sources and
reproduction instructions](independent-protocol.md) and exclude all 136
questions there and all 84 in the [source comparison](selection-protocol.md).
Keep passages, answers, identities, journals and responses private.

- For single-source extraction, use the [SQuAD 1.1 training
  JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json)
  from [Rajpurkar et al.](https://aclanthology.org/D16-1264/). Select one
  question per unused article with a matching character offset and two
  distractors from that article without the answer string. Use paragraphs
  of 160 to 350 characters. Label the whole answer paragraph as support.
  One annotation suffices here. No model training takes place.
- For two-source questions, use the pinned [HotpotQA](https://hotpotqa.github.io/)
  distractor validation data from [Yang et al.](https://aclanthology.org/D18-1259/).
  Keep two annotated sentences in different articles and one distractor.
  Use full articles of 125 to 360 characters including the title. Exclude
  all SQuAD titles, earlier HotpotQA titles and repeated two-word HotpotQA
  question openings. Keep equal numbers of literal bridges and yes/no
  comparisons per split.
- Protect eight lower-pressure lookups per seed from the separate
  [SQuAD development file](https://rajpurkar.github.io/SQuAD-explorer/).
  Use four distinct paragraphs per unused article, with no distractor.
  Cut the paragraph at the last period followed by a space within the first
  330 characters before inspecting answers. Require at least three agreeing
  annotations and check the exact location. This is a different task format
  in the same domain. It cannot establish retention across subjects or skills.

Both reading datasets are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Credit the upstream authors. The coding assistant selected, filtered and
reordered examples programmatically. There is no new independent review of
the resulting labels or distractors. Pretraining overlap is possible.

Each development block and each of three fresh validation blocks has four
single-source and four two-source questions. Each test has eight single-source
and four two-source questions. Rotate the single support or single distractor
through the three positions. Across seeds each slot appears equally often
per split and type. Keep whole families together. Reject ID, question,
numeric template, family and passage overlaps between studies.

## Decision sequence

1. Check the three plans and runtime. Use `rsi probe --check-controls` on
   development only. Count 48 calls separately from the searches. Require
   at least two of the six candidates to change at least two of eight final
   inputs for **each** seed. Each fixed control must verify at least one of the
   24 development answers overall. Stop the entire comparison on failure.
   Do not pick policies, seeds or cases from probe results.
2. Follow the [original rules](rsi-protocol.md) unchanged on Qwen3-1.7B MLX
   4-bit, thinking off, greedy and without a teacher. Use fresh processes
   and journals. Each strategy proposes three distinct settings. Compare
   with FIFO, lexical and the relevant incumbent. Keep the same cost, loss,
   invalidity and verified-gain requirements. Count physical calls including
   warm-up. A plan reserves at most 333 calls and 106,560 tokens per seed
   within the existing limits of 512 calls, 163,840 tokens, 900 seconds
   and 8 GiB. Stop on error. No retry of a sealed test.
3. After all seals, reconstruct final prompt tokens offline for evaluated
   settings only. Compare each with its own uncompressed control and check
   totals against recorded inputs, evictions and compactions. Report paired
   losses, gains, cost and family sign tests by seed. Count a shared
   intervention once for exposure. If no trial passes screening, its last
   test measurement is diagnostic only.

The 8-case validation blocks and 12-case tests are below the 32-case
confirmation minimum. No run can authorize activation. The study changes
neither model weights nor ordinary behavior. Selection effects, timing noise,
small samples, different tasks per seed and repeated comparisons preclude
a general capability claim.

## Reproduction

Use the pre-inference revision and a fresh private directory. SOURCE holds
the pinned development JSON and HotpotQA JSONL. TRAIN points to the SQuAD
training file. PRIOR and SELECTION are the earlier case files. WORK must
not exist yet. MODEL is the local snapshot. Use the locked MLX environment.

```sh
set -eu
umask 077
python research/prepare_pressure.py "$SOURCE" "$TRAIN" "$PRIOR" "$SELECTION" "$WORK"
python research/audit_pressure.py "$WORK" --preflight
for seed in 101 211 307; do
  thlab --no-animation rsi probe "$WORK/cases-$seed.json" --model "$MODEL" \
    --check-controls > "$WORK/probe-$seed.json"
done
python research/audit_pressure.py "$WORK" --check-probes
for seed in 101 211 307; do
  thlab --no-animation rsi run "$WORK/cases-$seed.json" --seed "$seed" \
    --model "$MODEL" --out "$WORK/run-$seed" --format text
done
python research/audit_pressure.py "$WORK" --export "$MODEL" > "$WORK/results.json"
```

A fresh reproduction will have different timings and journal digests.
The original operator can compare the private probes and sealed test
measurements with the published aggregates using
`python research/audit_pressure.py "$WORK"` without loading a model.
