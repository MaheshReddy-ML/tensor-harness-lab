# Astra research campaigns

Use this experimental module to ask whether a change survives removal of the teacher. Astra is a controller role. The reference workflow uses local JSON reports written by a researcher or a coding assistant. There is no hosted Astra service or automatic upload.

## Reproduce the development pilot

Use an Apple Silicon machine and an existing dense MLX-compatible Qwen2.5 Instruct snapshot. The pilot used the 0.5B model at revision `7ae557604adf67be50417f59c2c2f167def9a775` in BF16, seed 42 and the default greedy MLX-LM generation settings. Set MODEL to the local snapshot directory. Run from the repository root.

```sh
uv sync --locked --extra mlx
source .venv/bin/activate
RUN=$(mktemp -d)
TENSOR=model.layers.0.self_attn.o_proj.weight
thlab campaign inspect "$MODEL" "$RUN" --tensor "$TENSOR"
thlab campaign trial "$MODEL" "$RUN" --tensor "$TENSOR" --report examples/adaptive-policy.json
thlab campaign trial "$MODEL" "$RUN" --tensor "$TENSOR" --report examples/adaptive-hybrid.json
```

For a new experiment, inspect `request.json` after each round and author a fresh report following its schema. The supplied examples are specific to seed 42 and the pilot's development failures. The controller stops accepting proposals after a win. Run the second example only if the first was rejected. The optional tensor flag permits all columns on that specific matrix, including a temporary sensitivity probe. Omit it for pure harness research. Keep the model, permissions, mode and seed identical across rounds.

Run the following command once after selection is final. This seals discovery even if the student evaluation is interrupted. Retrying reads the verified result when available.

```sh
thlab campaign freeze "$MODEL" "$RUN"
```

On other machines, use `uv sync --locked` and `uv run --frozen pytest -q tests/test_astra.py tests/test_react.py tests/test_probes.py tests/test_episodes.py`. These tests include simulated positive and negative outcomes.

## Read a campaign without loading a model

```sh
thlab campaign status "$RUN"
thlab campaign status "$RUN" --json
```

The table compares each candidate with standard ReAct and lists concerns against each required control. Exact counts grade answers. Grounding also requires the expected source keys. Verified counts require grounding and all scored lookup and calculation milestones. A guessed remainder can be exact without qualifying as verified. This check measures observable outcomes and does not establish correct reasoning or uniquely identify how the model obtained an answer.

For new campaigns, protocol 2 applies the same two-win threshold to verified outcomes as to exact and grounded answers. No previously completed case may stop completing. Total invalid calls must not increase. Malformed resource measurements block promotion. Both development and validation must pass against every required control. The frozen test reports concerns separately and cannot trigger another optimization cycle. A concern on that test means the run needs review before deployment, even if validation passed.

Status recomputes review flags under current rules without changing the saved verdict, training the student or invoking a teacher. Historical frozen records remain readable. Start a new campaign directory for protocol 2. The original module command `python -m tensor_harness_lab.campaign` remains available. Terminal progress runs on stderr when interactive. Pass `--no-animation` after the stage to disable it or set `NO_COLOR=1` for plain progress.

## How a trial works

1. The student returns short JSON summaries and one action at a time. It can look up an episode key, calculate with bounded integers, or finish. Only the evaluator sees reference answers. The harness retains whole observations and records what stayed visible. It detects three identical actions and tracks repeated summaries. An episode has up to eight steps, 128 generated tokens per step, a 2,048-token window, 8,192 cumulative tokens and a cooperative 60-second deadline. The CLI isolates each stage in a subprocess with a 900-second default deadline (`--seconds`) and an 8 GiB MLX allocation limit.
2. At the episode boundary the controller saves the baseline. `--mode full` allows the teacher to review all development episodes. The default `failure` targets failures with a successful example when available. Both permit three attempts. `restricted` permits one. Invalid and interrupted calls count. Compare modes in separate directories with matched seeds. These are episode-level interventions. The teacher never supplies a student action.
3. A teacher identifies a case and zero-based step, a failure class, two to four competing hypotheses, confidence and an experiment. Send only the development request to a trusted teacher. The SDK accepts a `Teacher.propose(request) -> Proposal` adapter through `astra.discover`. Return a report of at most 8,192 bytes. File-based token and time costs are unknown and remain null. Keep teacher accounting separate from student costs. The request carries prior decisions and paired development evidence. Duplicate programs skip evaluation.
4. Empty harness and edits abstain. Policy switches cover planning, verification, error recovery, evidence priority, short histories, strict summaries, adaptive menus and step limits. Adaptive mode removes the lookup example with no keys and prompts for a final answer on repetition or at the step limit. Only typed actions run. No generated Python, paths, shell commands or arbitrary prompt text enter the policy.
5. For weight experiments, [the existing operators](architecture.md#teacher-program-schema-and-trust-boundary) apply. Each project-out probe uses its tensor name as ID. The first two development prompts define the activation contrast. The inspection records top-token probabilities and logit sensitivity to a temporary 1% reduction in one column when supported. Neither associates a layer with a reasoning skill. Edits allow two operations, 64 columns each, 200,000 entries total and a relative norm up to 0.25. Random controls use the same columns and pre-rounding norm with seeds 6741 and 98821. Check the actual native changes after rounding.
6. The controller snapshots tensors between complete episodes, verifies sparse writes and restores the original on exit. MLX starts each generation with a new cache. Stateful adapters must invalidate caches with `invalidate_cache()` and have exclusive use of their model. The diagnosed task is replayed from the beginning as assisted evidence. Independent comparisons start afresh and exclude that assisted row.
7. A hybrid trial crosses original, targeted and two random weight conditions with direct, reasoning-only, standard ReAct and policy ReAct. The interaction in percentage points is the policy effect under targeted weights minus its effect under original weights. Compare tool-dependent and standalone groups separately. Direct and reasoning-only arms have no tools. Exact match alone does not certify tool use. Grounding requires the specified lookup keys. Step accuracy measures observable lookup and calculator milestones.

## Selection and recovery

Each split has 12 seeded synthetic cases, one per family including transfer, with math and logic as locality checks. Development and validation must each gain at least two exact and two grounded answers with no losses, at most 1.5 times the total tokens and twice the elapsed time of each required control. A targeted edit must beat same-policy original and random arms. A hybrid must also beat each single intervention. Reject early on development failure. These thresholds screen candidates for further study. Shared templates, a small sample, repeated development selection and noisy timings limit inference. Paired 95% Hoeffding intervals assume independent case pairs. Use independently curated private assessments for scientific claims. The public generator cannot guarantee secrecy or exclude pretraining overlap.

Keep the run directory private. `state.json` contains raw traces, hashes, costs, arm metrics and decisions. Its digest detects accidental damage. It cannot authenticate a malicious writer. The run lock prevents concurrent writers. A failed trial leaves the base checkpoint untouched on disk. If rollback fails, discard the in-memory adapter and reload the original snapshot. A new process can read the last atomic state and use any remaining attempts. A crash during a trial can require recomputation.

`test.json` records the independent evaluation. Copy only `freeze.json` to a private directory for independent use with the same code, dependencies and base snapshot. It holds the selected program and integrity metadata without teacher narratives. Recomputed edits must match native tensor digests. To run a new task use `astra.run_independent(student, directory, task)` with a `react.Task`. Its answer field is for grading only. A rejected campaign uses the original student and standard ReAct. No model files are rewritten.

## Development pilot, December 12, 2026

These are strict exact matches out of 12 on the same synthetic development cases. A Codex-mediated file teacher proposed an adaptive policy after observing repeated invalid lookups, then a four-column projection to test whether the intervention added value. The table uses the hybrid trial's matched arms.

| Weights | Direct | Reasoning | Standard ReAct | Adaptive ReAct |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 1 | 0 | 1 |
| Targeted | 0 | 2 | 0 | 1 |
| Random 6741 | 0 | 2 | 0 | 1 |
| Random 98821 | 0 | 1 | 0 | 1 |

The hybrid tied policy alone and both policy-matched random controls. It failed all six tool-dependent cases. Its single win over original standard ReAct gives an estimated +8.3 percentage points with a conservative paired interval of −70.1 to +86.7 points. The interaction estimate is zero. The native edit changed 3,144 BF16 values (Frobenius norm 0.00568). Both proposals failed development screening, so neither advanced to validation. There is no demonstrated independent improvement. The locked historical research remains separate.
