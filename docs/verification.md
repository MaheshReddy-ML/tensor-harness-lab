# Release audit

## Software and installation

The v1.0.0 verification suite covers the three optimization modes, paired random controls, rejection of regressions, protection against custom MLX architecture loading, declarative schema bounds, denied tensor permissions, dtype and finite-value validation, checkpoint integrity, interruption, resume, rollback, local export, provider failures, and CLI workflows. On Python 3.12, the suite measured 74% statement coverage across the package. MLX is tested separately on actual snapshots.

Ruff, mypy, the wheel and sdist builds, and the locked research scalar check were exercised locally. The release assets include SHA-256 sums and CycloneDX SBOMs for the locked core and Apple Silicon MLX runtimes. pip-audit reported no known vulnerabilities in those resolved environments at release preparation. A point-in-time advisory result is limited to known advisories and does not certify the dependencies.

## System and research boundaries

- **Security:** the loader rejects snapshot-supplied Python prior to MLX-LM. The tensor interpreter cannot execute arbitrary programs. The package assumes a private, trusted local store and does not authenticate a hostile local store writer.
- **Reliability:** a prior checkpoint remains active after an interrupted write. Complete arm results and a saved teacher proposal are reused only with matching inputs. The interrupted arm is rerun. Use one optimizer per run directory.
- **Hardware:** BF16 activation capture and a one-value native edit restored successfully. A Qwen3 1.7B 4-bit snapshot reloaded for inference. Both smoke comparisons returned zero exact answers under strict grading. [Compatibility](compatibility.md)
- **Research:** the aggregate outputs match the frozen evidence. The larger study's token reductions came with lower exact accuracy. The secondary base-instructions ablation is not proof of general superiority. The original locked weight edit tied the baseline.
- **Developer experience:** core examples use a deterministic fixture and do not require credentials. A custom provider is trusted host code. PyPI publication, remotely hosted evaluation, and unsupported backends are outside this release.

See the [threat model](tensor-harness-lab-threat-model.md), [license report](licensing.md) and [reproduction instructions](../research/README.md).
