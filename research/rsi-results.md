# Frozen context search · generation log

**Keep the existing behavior.** Across three seeds, the development-guided
search and the equally budgeted random search each screened nine proposals.
Neither found a candidate that improved verified answers over the controls.
The two searches kept their initial lexical parent throughout. No checkpoint,
model weight, instruction, renderer or default changed.

[Protocol](rsi-protocol.md) · [Input and runtime lock](rsi-lock.json) ·
[Aggregate measurements and paired decisions](rsi-results.json) ·
[Input audit](rsi-prompt-changes.json) · [Reproduction](../docs/rsi.md#run-and-inspect-the-experiment)

The December 27, 2026 pilot used a local Qwen3-1.7B-MLX-4bit snapshot on
Apple Silicon with 16 GiB of unified memory. Commit `0ceaee6` froze the
controller, gates, generator, model fingerprint and three study digests
before inference. This is a local version record, not an external registration.
The coding assistant implemented the software, generated synthetic examples,
ran the comparison and prepared this analysis. No runtime teacher or human
review of individual labels was used. The fixed example instruction came
from the earlier prompt study. That study's evaluation cases were excluded.

## What the searches tried

Each proposal varied only retention and a per-document compaction cap. The
guided rule reacted to missing evidence and evictions in development. Random
search drew from the same six settings without replacement. Each column of
scores below gives **exact / verified** counts out of eight validation
questions. An exact answer may still have an invalid citation. Both searches
used the same fresh validation block in each row. Blocks differ across rows.

| Seed | Round | FIFO | Lexical | Guided trial | Score | Random trial | Score | Exact losses vs lexical, guided / random |
|---:|---:|---:|---:|---|---:|---|---:|---:|
| 17 | 1 | 4 / 0 | 4 / 0 | lexical-16 | 4 / 0 | fifo-32 | 4 / 0 | 0 / 0 |
| 17 | 2 | 3 / 1 | 4 / 1 | fifo-16 | 2 / 1 | fifo-16 | 2 / 1 | 2 / 2 |
| 17 | 3 | 2 / 0 | 5 / 0 | lexical-32 | 5 / 0 | lexical-48 | 5 / 0 | 0 / 0 |
| 43 | 1 | 3 / 0 | 5 / 0 | lexical-32 | 5 / 0 | lexical-16 | 5 / 0 | 0 / 0 |
| 43 | 2 | 2 / 0 | 5 / 0 | fifo-32 | 2 / 0 | lexical-48 | 5 / 0 | 3 / 0 |
| 43 | 3 | 4 / 1 | 5 / 1 | lexical-16 | 5 / 1 | lexical-32 | 5 / 1 | 0 / 0 |
| 89 | 1 | 2 / 0 | 5 / 0 | lexical-32 | 5 / 0 | lexical-16 | 5 / 0 | 0 / 0 |
| 89 | 2 | 4 / 1 | 4 / 1 | fifo-32 | 4 / 1 | fifo-32 | 4 / 1 | 1 / 1 |
| 89 | 3 | 4 / 0 | 5 / 0 | lexical-16 | 5 / 0 | lexical-48 | 5 / 0 | 0 / 0 |

**Every row was rejected.** All 18 proposals failed to gain verified answers
in both development and validation. Six guided and five random proposals also
lost at least one exact answer against a fixed control. The second round of
seed 89 shows why individual pairing matters. Each policy got four exact
answers, yet both trials lost a previously correct lexical answer. The
machine-readable log includes the other losses and rejection reasons.

Across the 72 validation questions, guided and random trials scored 37 and 40
exact answers. The unchanged lexical control scored 42 and FIFO scored 28.
All four verified 3/72. The 24 unrelated arithmetic questions yielded zero
exact or verified answers for every measured policy. This floor makes
regression protection uninformative for knowledge retention in this pilot.
All runs stopped at the three-round plateau limit.

## Sealed test diagnostics

The test measured both fixed policies and the last rejected trial of each
search. The latter are diagnostic comparisons only. There was no successful
lineage to confirm. Every seed's selected policy was `lexical-0`. No test
outcomes were returned to proposal generation.

| Policy | Exact /36 | Verified /36 | All excerpts present | Invalid replies | Input + output | Inference seconds |
|---|---:|---:|---:|---:|---:|---:|
| FIFO | 10 | 1 | 15 | 33 | 9,123 + 554 | 9.32 |
| Lexical | 19 | 1 | 26 | 34 | 9,123 + 474 | 8.78 |
| Guided diagnostic | 19 | 1 | 26 | 34 | 9,123 + 474 | 8.76 |
| Random diagnostic | 19 | 1 | 26 | 34 | 9,123 + 474 | 8.62 |

Relative to lexical, the guided diagnostic gained and lost zero verified
answers, gained and lost zero exact answers and introduced zero invalid
responses. The same holds against the random diagnostic. Relative to FIFO it
gained nine exact answers, lost none and introduced one invalid response.
Uncompressed lexical retention already attained the same exact count.
Neither search added a verified gain or token reduction.

Lexical and both diagnostics verified 1/18 single-source and 0/18 two-source
questions. They had 13 and six exact answers on these categories respectively.
Of 36 guided diagnostic replies, 33 cited an ID outside the final context,
one failed to parse below the cap, one lacked complete support and one
passed. The aggregate record cannot identify which ID was supplied or why.
The mechanism for incorrect citations is an open question.

All six paired test families tied on verified outcome within each seed
(two-sided sign p = 1). This is weak evidence about unseen families. Even
assuming six independent families with the same probability of any verified
change, observing zero changes leaves a one-sided 95% upper bound of
`1 − 0.05^(1/6) ≈ 39.3%` per seed. Templates recur across seeds and these
synthetic families are not a random sample of real tasks. The pooled counts
are descriptive. Do not infer statistical equivalence.

## Did compaction change the input?

After the locked runs, an [offline diagnostic](rsi_prompts.py) reconstructed
the actual token sequences using the same snapshot tokenizer, prompt builder,
record order and harness. It checked aggregate input counts, compactions and
evictions against all 720 measured case-policy pairs. It never called model
generation, rescored an answer, changed a gate or selected a policy.

| Split | Unique compacted policy–case comparisons | Changed prompt tokens vs matching uncompressed retention |
|---|---:|---:|
| Development | 104 | 4 |
| Validation | 128 | 5 |
| Unrelated regression | 104 | 0 |
| Test | 72 | 0 |

The last column counts unequal **sequences**, not the number of individual
tokens changed. The two test diagnostics recorded 144 compactions between
them. All 72 final inputs still matched their lexical controls token for token.
A document can be shortened and then evicted during fitting. Counts of actions
alone therefore overstate exposure to this intervention. This post hoc check
describes the realized treatment and cannot rescue a rejected trial.

## Compute and next questions

| Seed | Physical calls | Logical tokens | Wall seconds | Guided / random last trial |
|---:|---:|---:|---:|---|
| 17 | 249 | 57,191 | 60.67 | lexical-32 / lexical-48 |
| 43 | 241 | 55,931 | 57.92 | lexical-16 / lexical-32 |
| 89 | 233 | 54,472 | 57.58 | lexical-16 / lexical-48 |

Totals were **723 calls, 167,594 tokens and 176.17 wall seconds**, including
three unrelated warm-ups. Each strategy had 216 logical candidate calls
across development, validation and regression, costing 46,134 guided and
46,135 random tokens. Identical policy-case evaluations were shared. These
logical charges cannot be added to physical totals. Peak MLX allocation was
1.195 GiB. No processed-token counter was available. All three fingerprints
matched the lock before and after inference.

A fresh study should first check on development cases whether the proposed
interventions change the final inputs, whether citations can be graded with
enough variation, and whether the unaffected control suite has successes
to protect. Lock it separately and keep this assessment closed. The pilot
establishes that rejection and evidence collection work. It cannot establish
recursive capability growth, retention of unrelated knowledge, or improvement
of the search mechanism itself.

## Verify without inference

From the checkout with the package installed, run
`python research/audit_rsi.py`. With the original private run directories
add `--private "$PRIVATE"` to compare against the journals and verify the
runtime, plans, model and terminal digests. A new run has its own timing and
journal digests. With the original snapshot and regenerated inputs, run
`python research/rsi_prompts.py "$MODEL" "$PRIVATE"` and compare the output
with [the recorded differences](rsi-prompt-changes.json). The prompt audit
loads the local snapshot but uses a capture adapter for every generation call.
