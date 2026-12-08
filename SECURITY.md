# Security policy

Use GitHub's **Report a vulnerability** form in the repository's Security tab. Include the version, affected boundary, and a small sanitized reproduction. Keep real data, credentials and weights out of the report. The supported release line is 1.0.x.

Tensor Harness Lab is a local toolkit. Run it with your own permissions and keep run stores private. Use trusted model snapshots and trusted SDK providers. Review [the threat model](docs/tensor-harness-lab-threat-model.md) before evaluating data from another party or wrapping the CLI in a service.

Use `thlab report` to share the selected aggregate metrics, gate outcomes, and checkpoint identifiers. Review that output before sharing, especially when an experiment has small groups or sensitive outcomes. Keep the original run directories private.
