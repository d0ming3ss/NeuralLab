"""Inference: models, inputs, sessions and `InferenceTrace` (Phase 2B).

This package defines the backend-independent contract; engines live in
`nnlab.backends` (the NumPy reference: `nnlab.backends.numpy_reference`).
It never imports `nnlab.numpy_nn`, `nnlab.backends`, the trainer or run directories.
See docs/inference.md.
"""

from nnlab.inference.bundle import BundleError, read_trace, write_trace
from nnlab.inference.derived import Contributions, neuron_contributions
from nnlab.inference.inputs import (
    DatasetInput,
    Flatten,
    InputError,
    InputSample,
    Normalize,
    ToFloat,
    array_input,
    dataset_input,
    dataset_sample,
    steps_from_json,
)
from nnlab.inference.model import ModelError, ModelSnapshot, load_model, snapshot_from_params
from nnlab.inference.session import (
    InferenceEngine,
    InferenceError,
    InferenceSession,
    ModelPass,
    StepRun,
    TraceTooLargeError,
)
from nnlab.inference.trace import InferenceTrace, Stage, TensorRecord, TraceError
from nnlab.inference.verify import Check, Verification, verify_trace

__all__ = [
    "BundleError", "Contributions", "Flatten", "InferenceEngine", "InferenceError",
    "InferenceSession", "InferenceTrace", "InputError", "InputSample", "ModelError",
    "ModelPass", "ModelSnapshot", "Normalize", "Stage", "StepRun", "TensorRecord",
    "ToFloat", "TraceError", "TraceTooLargeError", "Check", "Verification", "verify_trace",
    "DatasetInput", "array_input", "dataset_input", "dataset_sample", "steps_from_json",
    "load_model", "neuron_contributions", "read_trace", "snapshot_from_params", "write_trace",
]
