# Diagnose and replay a failed ReAct action

Use `thlab repair` for a bounded research study. Use [campaign](astra.md) for the earlier episode-level experiment. Both leave the model snapshot unchanged. Phase II has its own [selection rules](repair-protocol.md), [architecture](architecture.md#repair-studies) and private run directory.

Read a [paired comparison of saved arms](paired.md) to check lost answers, missing evidence and cost per verified success.

## Promotion in 1.6

New studies lock repair protocol 3. A candidate must strictly increase verified successes over adaptive B on development, validation and the independent final test. A tie keeps B, even if the candidate is faster. All earlier preservation, reliability, matched-control and cost checks still apply. Unrelated regression cases require preservation without a gain. Check the `failures` field for each arm.

The [Phase II preregistration](repair-protocol.md) and completed decisions remain historical records. Read them with `thlab repair status`. Finish interrupted earlier studies with the original version, or start a new study in a fresh directory. Never change a lock to upgrade it.

## Upgrade from 1.2.0

Review the [support policy](../SECURITY.md#supported-releases) and [upgrade checklist](../README.md#upgrade-an-existing-installation) before switching environments.

The 1.2.1 release introduced repair protocol 2 and campaign protocol 3. Malformed actions receive a JSON format rejection distinct from a missing summary. Start fresh for unfinished studies. Completed records remain readable with status. For Qwen3 with thinking disabled, prompt handling and the fingerprint changed. Recreate affected checkpoints and runs instead of transplanting old overlays or editing fingerprints. Use the original release and lock to replay a historical setup.

The new trace fields `failure_detail` and `output_at_cap` distinguish malformed JSON, missing summaries, noninteger calculator operands and history fields echoed into actions. The cap marker records length, without assuming a cause. Status reports separate counts of raw invalid generations, rejected tool calls and invalid tool executions. Never use the frozen test to select new settings. [Development follow-up](action-study.md)

## Reproduce the first study

For an exact historical protocol reproduction, check out tag `v1.2.0` first. Use the locked MLX environment on Apple Silicon, a local Qwen2.5-1.5B-Instruct BF16 snapshot at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and an empty private directory. Set MODEL to that local snapshot. The following commands use the study's recorded proposal. They require no teacher service.

```sh
uv sync --locked --extra mlx
export PATH="$PWD/.venv/bin:$PATH"
RUN="../repair-study"
thlab repair lock "$MODEL" "$RUN" \
  --tensor model.layers.0.self_attn.o_proj.weight \
  --tensor model.layers.7.self_attn.o_proj.weight
thlab repair observe "$MODEL" "$RUN"
for step in 0 2
do
  thlab repair diagnose "$MODEL" "$RUN" --case repair-dev-wages-0 --step "$step"
done
thlab repair nominate "$MODEL" "$RUN" --case repair-dev-wages-0 --step 0 \
  --report examples/repair-proposal.json
thlab repair screen "$MODEL" "$RUN"
thlab repair status "$RUN"
thlab repair evaluate "$MODEL" "$RUN"
thlab repair freeze "$MODEL" "$RUN"
thlab repair status "$RUN" --json
```

Compare the protocol digest with [the original lock](../examples/repair-protocol.json). For another model, choose authorized dense tensors and obtain a new proposal. Omit all tensor flags for harness-only work. To check only the nominated harness on four development cases of a second model, use `thlab repair transfer OTHER_MODEL NEW_RUN --source "$RUN"`. A transfer run has no weight permissions or deployment decision.

## Read the evidence

- Start with `failures.json`. Indices start at zero. An unexpected tool sequence or intermediate value warrants inspection. An alternative correct strategy can differ from the reference path.
- Inspect `diagnostic-INDEX-STEP.json` locally. It contains the public question, original actions, student summaries, retained keys and context changes, suffix trials and conditional first-token distributions. A summary can be wrong. The action probabilities assume an explicit JSON prefix and do not measure unconstrained action frequency.
- Compare unchanged replay with observation formatting, evidence packing, schema, preconditions, recovery and verification changes. Check whether the unchanged trajectory reproduces before interpreting differences. The adaptive forced finish can override instructions. A zero activation contrast supplies no weight candidate.
- For a new study, give a trusted teacher only development evidence. Implement the SDK Teacher protocol or supply a JSON file like [the example](../examples/repair-proposal.json). The cause uses the vocabulary in `astra.CAUSES`. Require competing hypotheses, confidence, benefit, cost and regression risk. Empty policy and null tensor and dose abstain. Change either component or both. Only probed tensors and doses are eligible. No arbitrary teacher text enters a student prompt.
- Examine `ledger.json` for the assisted replay, provider costs and rejected attempts. Unknown teacher cost is null. Each attempt consumes a slot before calling the provider. Screening seals the last completed nomination. A rejected last attempt blocks screening. The four diagnostic packets and two proposal attempts are upper bounds.
- Inspect `screen.json`, `dev.json`, `validation.json` and `regression.json`. The rows live in separate SPLIT-ARM files. E and G suffixes identify the two random seeds. Compare paired gains, losses, CIs and gate failures alongside the Pareto set. First pass means exact with no invalid generation. Argument validity measures schema and execution validity among recognized tools. Step accuracy checks retrieval and calculator milestones.
- Inspect `selection.json` before opening the final test. Among eligible candidates, prefer validation verified count, then exact count, fewer invalid generations and fewer tokens. `seal.json` binds that decision before the test. `final.json` records the independent decision. Only the selection can pass. Failure keeps B. Call `repair.independent(student, directory, task)` to run that decision on a new Task. No global checkpoint pointer changes.

## Recovery and trust

Status reads aggregate files without loading MLX. Live terminal updates use stderr. Redirect stdout for JSON or use `--no-animation`. The CLI worker defaults to 1,800 seconds per stage, configurable with `--seconds`. The MLX memory limit is 8,192 MiB. Give a trusted SDK adapter exclusive ownership and its own process deadline. The SDK does not sandbox provider code.

Resume an interrupted comparison by repeating its command. It validates saved prefixes and generates missing episodes. Never delete a seal to retry an unfavorable result. Protect private artifacts and keep the original source revision. Atomic writes, file locks and SHA-256 digests detect mismatches and accidental corruption. They do not authenticate a malicious local writer. Use only the isolated read-only lookup and integer calculator for replay.

## Initial development evidence

On 27 development cases, standard ReAct scored 5 exact and 5 verified. The accepted adaptive policy scored 10 exact and 6 verified. The proposed harness scored 8 exact and 5 verified, with 93 invalid generations in 138 attempts versus 14 in 77 for the adaptive policy. See [issue 22](https://github.com/MaheshReddy-ML/tensor-harness-lab/issues/22). The four-case targeted screen tied both random edits and adaptive execution at one verified success. The hybrid and its two controls had zero. Neither weight family advanced. These development results do not demonstrate a general reasoning gain.
