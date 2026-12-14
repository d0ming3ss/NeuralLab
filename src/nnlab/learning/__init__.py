"""Training-step traces (Phase 4): contract, bundles and float64 verification.

Backend-independent: nothing here imports the math core or a backend. Recording
lives in `nnlab.backends.numpy_steptrace`, the command line in `nnlab.steptrace`.
"""

from nnlab.learning.bundle import TRACE_DIR, read_step_trace, write_step_trace
from nnlab.learning.trace import (
    MAX_STEPS,
    Step,
    StepTensor,
    StepTrace,
    StepTraceError,
    expected_tensors,
    parameter_names,
    tensor_kind,
)
from nnlab.learning.verify import verify_step_trace

__all__ = [
    "MAX_STEPS", "TRACE_DIR", "Step", "StepTensor", "StepTrace", "StepTraceError",
    "expected_tensors", "parameter_names", "read_step_trace", "tensor_kind",
    "verify_step_trace", "write_step_trace",
]
