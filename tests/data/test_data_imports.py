"""Importing `nnlab.data` alone must not pull in training, a backend or a framework.

`tests/test_boundaries.py` checks the import statements; this checks what is
actually loaded, with nothing else imported first.
"""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"


def test_importing_the_data_package_loads_nothing_else_of_nnlab():
    code = (
        "import sys, nnlab.data\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('nnlab', 'torch')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == str(
        ["nnlab", "nnlab.data", "nnlab.data.batching", "nnlab.data.dataset",
         "nnlab.data.synthetic"]
    )
