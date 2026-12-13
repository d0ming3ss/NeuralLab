"""NumPy reference inference engine: the Phase 1A `MLP` behind `InferenceEngine`.

Every model tensor of a trace comes from one call of `MLP.forward_trace` (D18),
the same arrays the training forward pass computes; nothing is re-implemented
here. Postprocessing uses `activations.softmax` from the math core:
- probabilities = softmax(logits) over the classes, in the model dtype;
- prediction    = argmax of the logits (first index on ties, like `MLP.predict`);
- ranking       = classes by descending logit, ties in ascending class order.

The model is built with `MLP.from_params` (no random initialization) from the
snapshot's read-only parameters; the engine never changes them. Device
evidence is "none": this is CPU NumPy and says so.
"""

import platform
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from nnlab.inference.model import ModelSnapshot
from nnlab.inference.session import ModelPass, model_tensor_ids
from nnlab.numpy_nn import activations
from nnlab.numpy_nn.model import MLP

ENGINE_NAME = "numpy-reference"


class ReferenceEngine:
    """Executes a `ModelSnapshot` with the NumPy math core."""

    def __init__(self, model: ModelSnapshot) -> None:
        if not isinstance(model, ModelSnapshot):
            raise TypeError(f"model must be a ModelSnapshot, got {type(model).__name__}")
        self.model = model
        self._mlp = MLP.from_params(dict(model.params), dtype=model.dtype)

    def describe(self) -> Mapping[str, Any]:
        return {
            "name": ENGINE_NAME,
            "precision": self.model.dtype.name,
            "versions": {"numpy": np.__version__, "python": platform.python_version()},
            "function": None,
            "compute_units": None,
            "device_evidence": {"level": "none", "detail": "CPU, NumPy reference implementation"},
            "model_pass": "single",
        }

    def run_model(self, x: np.ndarray) -> ModelPass:
        start = time.perf_counter_ns()
        trace = self._mlp.forward_trace(x)
        duration = time.perf_counter_ns() - start
        arrays = list(trace.inputs)                  # a0 .. a(L-1)
        tensors: dict[str, np.ndarray] = {"a0": arrays[0]}
        for layer, z in enumerate(trace.pre_activations, start=1):
            tensors[f"z{layer}"] = z
            if layer < self.model.num_layers:
                tensors[f"a{layer}"] = arrays[layer]
        assert list(tensors) == model_tensor_ids(self.model.num_layers)
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=duration)

    def postprocess(self, logits: np.ndarray) -> Mapping[str, np.ndarray]:
        logits = np.asarray(logits)
        return {
            "probabilities": activations.softmax(logits),
            "prediction": np.argmax(logits, axis=1).astype(np.int64),
            "ranking": np.argsort(-logits, axis=1, kind="stable").astype(np.int64),
        }
