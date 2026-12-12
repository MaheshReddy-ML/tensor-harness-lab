# Development roadmap

Tensor Harness Lab has a testable local workflow for evaluating and deploying a single teacher proposal. The locked study found token savings alongside an accuracy regression, and its internal weight edit tied the original model. The priorities below build on those results without changing the frozen experiments.

The [completed-run report](guide.md#share-a-completed-run) is implemented.

## Next milestones after 1.2.1

1. **Let teams test their own data.** Add a local, editable task pack with a command that checks split overlap, tool permissions, context budgets and scoring before loading a model. A new user should be able to run it from an installed wheel, recover after interruption and compare a candidate with their own baseline.
2. **Make regressions easy to explain.** Add a paired failure report that separates parse errors, action selection, bad arguments, missing evidence and final answers. Show exactly which development cases improved or regressed. Keep frozen case contents private and surface cost per verified success.
3. **Validate generalization.** Lock fresh, family-separated confirmation cases and a new unrelated regression suite before evaluating the strongest development candidate. Require retention of prior successes, lower invalid rate and fewer retries. Reject an edit that ties its matched random controls.
4. **Extend compatibility with evidence.** Add repeatable Apple Silicon hardware checks and a second adapter behind conformance tests. Verify token caps, cache invalidation, cancellation, fingerprint mismatches and rollback before advertising another backend.
