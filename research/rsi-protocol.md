# Phase A protocol · frozen context search

Freeze code, model identity, generated data hashes and this protocol before
pilot inference. Never reuse a historical assessment for selection.

## Design

Run Qwen3-1.7B-MLX-4bit, revision `21457c6f51ed54a7c16e988c0844db973815c137`,
thinking off, greedy, no teacher, rendering, actions, retries or writes. Use
the existing [short example](independent-lock.json) for every arm to hold
answer formatting fixed. This is an experimental condition. The default answer
instruction is unchanged. Context budget 320, generation cap 64, document cap
128. Compare FIFO and lexical retention without compaction. Start each search
from lexical. Candidates cross those retention rules with extractive caps of
16, 32 and 48 tokens. Contrasts with the same retention at cap zero isolate
enabling compaction. The two uncompressed arms isolate retention.

Use three independent generation seeds (17, 43, 89), each with 8 development,
24 validation, 8 unrelated regression and 12 test questions. Tasks are new
synthetic records with one-source extraction, two-source links and unrelated
numerical questions. Labels are generated from the records. Families stay in
one split. Allocate whole validation families to three disjoint rounds.
Repeated templates across seeds mean these are sensitivity checks, not
independent samples of real-world tasks. Keep test labels with the evaluator.

For each seed give both searches three proposals without replacement. The
guided rule uses missing evidence, verified outcomes and previous development
trials. Uniform random search ignores outcomes when choosing a trial. Both
inherit only screened parents. Use the same limits, one proposed setting per
round per strategy, identical paired cases and the same gates. Reuse identical
deterministic case-policy measurements within a run and report actual physical
cost separately. Randomize execution order reproducibly within measurement
blocks. No pooled significance claim across repeated controls or seeds.

## Decisions

For each search, compare every candidate with FIFO, lexical and its incumbent.
Require at least one net verified gain on development and on that round's
validation block against each distinct control. No earlier exact or verified
answer may be lost and no valid response may become invalid on development,
validation or regression. Regression needs preservation only. Require complete
telemetry and at most 1.25 times each control's total logical tokens, elapsed
inference time and peak allocator memory per split. Use the original strict
literal grader on final retained text and case-sensitive trimmed exact answers.
Track failure patterns, per-family changes, paired gains, losses and retained
answers. Report descriptive two-sided sign tests across non-tied families.
Templates, noisy timing, repeated selection and multiplicity constrain inference.

Stop at the generation or shared plateau limit (both three in this pilot),
on a resource violation or on error. No automatic restart. Seal both selected
policies before test. Where a search has no passing candidate, include its
last rejected trial on test as a labeled diagnostic only. Never reselect on
test. Compare the guided selection against the fixed controls, its prior
parent and the random selection. Approval additionally requires a screened
change, independent gains with preservation, at least 32 cases on the selecting
validation block and test, at least one percentage point verified gain and
two-sided family sign p ≤ 0.05 on both. A tie with random selection cannot
qualify. Human approval is a separate action. This scaled pilot is ineligible
by design, even if it has exploratory wins.

Before measuring the controls, warm up once on an unrelated prompt with an eight-token cap. Charge that call and its tokens to the physical budget. Write both hypotheses before measuring their candidates.

Limit each pilot run to 512 calls, 163,840 logical tokens, 900 seconds and
8 GiB MLX allocator peak. Abort if the snapshot changes. The allocator is
not a machine-wide memory cap. Record latency and failures, including
interrupted runs. Any protocol change after inference requires a separate
study. No tuning on pilot test results.
