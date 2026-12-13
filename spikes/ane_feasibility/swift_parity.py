"""Phase 2C spike: verify outputs written by the native `ane-probe` (Swift, Core ML).

The probe's `trace` function outputs for one fixed batch are replayed through a
recorded engine, so `verify_trace` checks the natively computed a0, z1, a1, z2, a2, z3
(every row) against the model's parameters.

    python spikes/ane_feasibility/swift_parity.py OUT_DIR PROBE_OUTPUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from coreml_engine import OUTPUTS  # noqa: E402

from nnlab.backends.numpy_reference import ReferenceEngine  # noqa: E402
from nnlab.inference import InferenceSession, ModelPass, array_input, snapshot_from_params, verify_trace  # noqa: E402


class RecordedEngine(ReferenceEngine):
    """Returns the tensors the native probe recorded (no computation of its own)."""

    def __init__(self, model, recorded, units):
        super().__init__(model)
        self.recorded, self.units = recorded, units

    def describe(self):
        return {**super().describe(), "name": "coreml-swift-probe (recorded)", "precision": "float16",
                "compute_units": self.units,
                "device_evidence": {"level": "profiled", "detail": "see spikes/ane_feasibility/REPORT.md"}}

    def run_model(self, x):
        return ModelPass(tensors=self.recorded, unavailable={}, duration_ns=0)


def main(out: Path, probe_json: Path) -> None:
    data = json.loads(probe_json.read_text())
    batch = data["batch"]
    w = np.load(out / "weights.npz")
    model = snapshot_from_params({k: w[k] for k in w.files}, provenance={"source": "spike"})
    x = np.asarray(data["input"], np.float32).reshape(batch, 784)
    recorded = {k: np.asarray(data["outputs"][k], np.float32).reshape(batch, -1) for k in OUTPUTS}
    trace = InferenceSession(RecordedEngine(model, recorded, data["units"])).run(array_input(x))
    verification = verify_trace(trace, model)
    ref = InferenceSession(ReferenceEngine(model)).run(array_input(x))
    print(f"rows {batch}, verify passed: {verification.passed}")
    for check in verification.checks:
        print(f"  {check.stage:12s} passed={check.passed} max_error={check.max_error} bound={check.bound} {check.note}")
    diff = np.abs(trace.values("z3").astype(np.float64) - ref.values("z3")).max()
    agree = int((trace.values("prediction") == ref.values("prediction")).sum())
    print(f"max |logit diff| vs float32 reference: {diff:.3g}; class agreement {agree}/{batch}")
    sys.exit(0 if verification.passed else 1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
