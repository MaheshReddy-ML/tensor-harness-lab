"""Fresh interpreters catch imports hidden by pytest's shared module cache."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "snippet",
    [
        """from tensor_harness_lab import Harness, Generation, TextStudent, answer, check_citations
assert not any('tensor_harness_lab.'+m in sys.modules for m in ('teacher','weights','checkpoint','repair'))
class Local:
    context_limit = 1024
    def encode(self, text): return list(text.encode())
    def decode(self, ids): return bytes(ids).decode()
    def prompt(self, system, user): return self.encode(system+user)
    def generate(self, ids, cap): return Generation('ok',2,0.)
assert answer(Local(),Harness(),'question',{'s':'data'})[0]=='ok'
""",
        """import tensor_harness_lab.cli as cli
sys.argv=['thlab','--help']
try: cli.main()
except SystemExit as exc: assert exc.code == 0
else: raise AssertionError('help did not exit')
assert 'tensor_harness_lab.repair' not in sys.modules
""",
        """import tensor_harness_lab.reporting
from tensor_harness_lab import optimize
assert callable(optimize)
""",
    ],
)
def test_lightweight_entrypoints(snippet):
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            f"import sys\nsys.path.insert(0, {str(src)!r})\n"
            + snippet
            + "\nassert not {'numpy','mlx','mlx_lm'} & set(sys.modules)",
        ],
        check=True,
        timeout=10,
    )


def test_public_sdk_exports():
    import tensor_harness_lab as sdk
    from tensor_harness_lab.optimize import optimize

    assert sdk.optimize is optimize
    assert all(callable(getattr(sdk, name)) for name in sdk.__all__)
