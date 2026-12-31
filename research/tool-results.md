# Shorter tool history saved retries but lost verified answers

**Keep adaptive B.** Removing previous summaries while retaining structured
actions and observations gave Qwen3 three new verified answers on 24 test
questions. It lost one previously verified answer. One case had more retries,
even as the total fell from 17 to seven. The candidate failed the preservation
rules. The dense checkpoint also lost five unrelated successes before its
interrupted test.

[Protocol](tool-protocol.md) · [Lock](tool-lock.json) ·
[Audit](audit_tools.py) · [Aggregate results](tool-results.json)

## Verified answers

The controls are standard ReAct, adaptive B, then B with finish guidance,
normalized observations or tool preconditions. The last column is B with
compact history. Each answer had to be exact and meet every required action
and evidence milestone. A dash indicates an unavailable comparison.

| Model | Split | Cases | Standard | B | Finish | Normalize | Preconditions | Compact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | Development | 12 | 1 | 3 | 3 | 3 | 7 | 4 |
| | Validation | 24 | 0 | 4 | 4 | 6 | 5 | 8 |
| | Unrelated | 12 | 5 | 10 | 10 | 10 | 10 | 5 |
| | Test | 24 | — | — | — | — | — | — |
| Qwen3-1.7B | Development | 12 | 3 | 3 | 3 | 3 | 3 | 3 |
| | Validation | 24 | 1 | 4 | 4 | 5 | 6 | 4 |
| | Unrelated | 12 | 9 | 8 | 8 | 8 | 9 | 9 |
| | Test | 24 | 1 | 4 | 4 | 4 | 7 | 6 |

Against B on Qwen3 test, three verified answers survived, three were gained
and one was lost. Two families improved, one declined and five tied
(two-sided family sign p = 1). Against tool preconditions the same candidate
lost four verified answers. Qwen2.5 validation gained five and lost one
relative to B. Three families improved, five tied (p = 0.25). The two models
shared cases and the six policies shared controls. These descriptive sign
tests do not resolve the small samples or the multiple comparisons.

## Reliability and cost

Each pair reads from adaptive B to compact. Invalid counts include all
malformed or rejected attempts. The last column counts cases with different
sequences of final prompt hashes, including changes in trajectory length.

| Model and split | Exact | Invalid / attempts | Retries | Repeated rejection | Tokens | Seconds | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 dev | 3 → 4 | 4/36 → 6/39 | 4 → 6 | 2 → 3 | 6,395 → 6,904 | 33.82 → 38.74 | 12/12 |
| Qwen2.5 validation | 6 → 8 | 17/82 → 23/83 | 14 → 22 | 3 → 1 | 16,418 → 15,079 | 87.58 → 87.18 | 24/24 |
| Qwen2.5 unrelated | 10 → 5 | 7/25 → 12/28 | 7 → 10 | 0 → 0 | 3,929 → 4,901 | 23.34 → 34.60 | 7/12 |
| Qwen3 dev | 3 → 3 | 0/19 → 0/19 | 0 → 0 | 0 → 0 | 3,264 → 3,083 | 6.24 → 5.95 | 6/12 |
| Qwen3 validation | 4 → 4 | 12/59 → 2/52 | 12 → 2 | 1 → 1 | 10,841 → 8,687 | 18.04 → 16.60 | 18/24 |
| Qwen3 unrelated | 8 → 9 | 0/13 → 0/13 | 0 → 0 | 0 → 0 | 1,928 → 1,887 | 4.43 → 4.23 | 1/12 |
| Qwen3 test | 6 → 8 | 18/67 → 8/57 | 17 → 7 | 1 → 0 | 13,203 → 10,397 | 26.09 → 21.30 | 17/24 |

All 720 episodes in complete splits had zero timeouts and zero executed
invalid calls. Qwen2.5 had at least one more invalid attempt on eight
validation cases and more retries on eight. Its aggregate validation
improvement therefore cannot establish reliable transfer.

## Interruption and reproduction

Commit `a032b7b` froze the 72 synthetic questions, policies, scoring and
runtime before inference. The coding assistant wrote the tasks and ran the
comparison. No teacher was used. Each family has only three instances.

Qwen2.5 stopped after 323 of 432 episodes. Those records and warm-up account
for 974 calls and 187,360 tokens. There was no completion receipt or final
fingerprint check. Commit `17f87fc` recorded a [post-interruption digest](tool-partial.json)
before analysis. The audit checks task and policy identities, order, effort,
grading, and that digest. It cannot recover the missing terminal checks.
All 35 observed test episodes count toward effort. The entire test split
is withheld from scoring. No protected question was repeated.

Qwen3 completed all 432 episodes, using 979 calls and 188,879 tokens including
warm-up in 339.78 seconds. Peak MLX allocation over complete splits was
3.14 GiB on Qwen2.5 and 1.34 GiB on Qwen3. Times describe this local run.

The original operator can run `python research/audit_tools.py "$WORK"`
against the private records and compare with the linked JSON. The
[original procedure](tool-protocol.md#reproduction) is for fresh independent
runs. Its normal reader still requires both completion receipts. Never
substitute a partial capture for a completed confirmation.
