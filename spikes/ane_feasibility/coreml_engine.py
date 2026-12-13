"""Phase 2C spike: a Core ML engine (run from Python) behind nnlab's InferenceEngine contract.

FEASIBILITY CODE. The product engine will run natively in the app (D21); this one
exists to measure placement and parity before any Swift product code is written.

- Uses the model's `trace` function: a0, z1, a1, z2, a2, z3 are real Core ML outputs.
- A model compiled for a fixed batch B receives the real rows followed by zero
  rows; only the real rows are returned. Each output row depends only on its own
  input row (matrix products and ReLU act row by row), so padding does not change
  the real rows — `verify_trace` checks every returned row against the model.
- Postprocessing (softmax, argmax, ranking) runs on the CPU in NumPy, as the
  product plan allows for post-model steps.
"""

import platform
import time

import numpy as np

import coremltools as ct
from nnlab.inference import ModelPass, ModelSnapshot

OUTPUTS = ("a0", "z1", "a1", "z2", "a2", "z3")


class CoreMLEngine:
    def __init__(self, model: ModelSnapshot, package: str, *, batch: int, layout: str = "linear",
                 units=ct.ComputeUnit.CPU_AND_NE, precision: str = "float16",
                 evidence=("planned", "MLComputePlan: every operation preferred on ANE")):
        self.model = model
        self.batch = batch
        self.units = units
        self.precision = precision
        self.evidence = evidence
        self._mlmodel = ct.models.MLModel(package, compute_units=units, function_name="trace")
        self._input = "x"  # the MIL program's argument name
        self._shape = (batch, 784) if layout == "linear" else (batch, 784, 1, 1)

    def describe(self):
        return {
            "name": "coreml-python-spike",
            "precision": self.precision,
            "versions": {"coremltools": ct.__version__, "macos": platform.mac_ver()[0]},
            "function": "trace",
            "compute_units": self.units.name,
            "device_evidence": {"level": self.evidence[0], "detail": self.evidence[1]},
            "model_pass": "single",
        }

    def run_model(self, x):
        n = x.shape[0]
        if n > self.batch:
            raise ValueError(f"at most {self.batch} rows per call")
        padded = np.zeros((self.batch, x.shape[1]), np.float32)
        padded[:n] = x
        start = time.perf_counter_ns()
        out = self._mlmodel.predict({self._input: padded.reshape(self._shape)})
        duration = time.perf_counter_ns() - start
        tensors = {k: np.asarray(out[k]).reshape(self.batch, -1)[:n] for k in OUTPUTS}
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=duration)

    def postprocess(self, logits):
        z = logits.astype(np.float64)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return {
            "probabilities": (e / e.sum(axis=1, keepdims=True)).astype(np.float32),
            "prediction": np.argmax(logits, axis=1).astype(np.int64),
            "ranking": np.argsort(-logits, axis=1, kind="stable").astype(np.int64),
        }
