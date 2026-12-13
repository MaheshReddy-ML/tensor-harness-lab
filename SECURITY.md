# Security policy

Use GitHub's **Report a vulnerability** form in the repository's Security tab. Include the version, affected boundary, and a small sanitized reproduction. Keep real data, credentials and weights out of the report.

## Supported releases

| Release line | Security maintenance |
|---|---|
| [Latest stable minor line](https://github.com/MaheshReddy-ML/tensor-harness-lab/releases/latest) | Fix affected versions here first. Use the newest patch on this line. |
| 1.0.x | Existing security support continues. Backport applicable fixes and verify them against the 1.0.x interfaces. |
| Other older lines | Assess backports case by case based on impact, compatibility and the availability of an upgrade. No routine backports. |
| Prereleases and development branches | Test builds only. Report suspected issues privately. |

For example, when 1.5.0 is the latest stable release, 1.5.x is the primary line. A 1.5.1 patch keeps that line current. A stable 1.6.0 moves the primary line to 1.6.x. The 1.0.x commitment continues. A release candidate does not change support. Check the relevant advisory for affected and fixed versions.

Use the [upgrade checklist](README.md#upgrade-an-existing-installation) to test a new version separately. If a compatible backport is impractical, document the impact, mitigation and upgrade path in the advisory.

## Local use

Tensor Harness Lab is a local toolkit. Run it with your own permissions and keep run stores private. Use trusted model snapshots and trusted SDK providers. Review [the threat model](docs/tensor-harness-lab-threat-model.md) before evaluating data from another party or wrapping the CLI in a service.

Use `thlab report` to share the selected aggregate metrics, gate outcomes, and checkpoint identifiers. Review that output before sharing, especially when an experiment has small groups or sensitive outcomes. Keep the original run directories private.
