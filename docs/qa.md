# QA and branch promotion

`main` is the production branch. `dev` integrates fixes. `QA` is the release candidate used for final regression testing. Routine work and new features enter `dev` through focused branches. Use the following promotion order.

1. Reproduce reported edge cases and record them in targeted tests. Run the fix on a development branch and integrate it into `dev`.
2. Bring `dev` up to date with the current `QA` tip and open a `dev` → `QA` pull request. Let CI verify the proposed merge before updating `QA`.
3. Check the exact `QA` tip again. Run the installed-wheel smoke test, the full test suite and the frozen aggregate audit. Use cached-model smoke checks for changes that touch the MLX adapter. If a check fails, fix it in `dev` and repeat the promotion.
4. Once the candidate is accepted, open a release promotion from the same repository's `QA` branch to `main`. Feature, fix and Dependabot branches target `dev`. Sync `dev` and `QA` with production before the next cycle.

GitHub CI checks the promotion source and tests Python 3.11 through 3.14. Protected targets require the `Branch promotion` check and all four `core` jobs. The CI source check reads the pull request's head and base identity. During bootstrap, a candidate inherits that check from the changes that introduce the workflow.

## Release support review

Before tagging a stable release, check the [support policy](../SECURITY.md#supported-releases) against the previous and proposed stable minor lines. Confirm which lines receive fixes, including 1.0.x. Record any change and migration steps in the release notes. Verify the [upgrade checklist](../README.md#upgrade-an-existing-installation) with an isolated install. Review backport applicability privately for security fixes.

## Edge-case acceptance checks

- Reject invalid configuration and incompatible snapshots before loading weights.
- Pair each evaluation case only once. Keep task and context constraints consistent between preflight and evaluation.
- Bound context actions and retain useful evidence within the configured budget.
- Reject invalid numerical inputs and oversized edits. Attempt to restore every temporary tensor even if one adapter restore fails.
- Preserve the accepted checkpoint through interrupted writes. Validate the integrity of resumed run artifacts.
- Keep terminal status separate from JSON output. Verify the wheel after a fresh install.
- Check that the installed wheel and source distribution contain the exact CPU profile manifest. Exercise development probe help without MLX and verify that opting into source diagnostics preserves every replay grade.
- Recheck frozen aggregate results without re-running model evaluations.
