"""Cap numerical library threads. This must run before NumPy is first imported."""

import os

for variable in (
    "VECLIB_MAXIMUM_THREADS",  # Apple Accelerate
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ.setdefault(variable, "4")
