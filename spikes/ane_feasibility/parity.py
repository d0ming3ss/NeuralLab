"""Phase 2C spike: Core ML traces vs the NumPy reference, per variant.

FEASIBILITY CODE. For every variant: N pixel-like inputs (uniform [0, 1)), each run
through the Core ML `trace` function (compute units CPU_AND_NE) and through the
NumPy reference engine. Reports:
- whether `verify_trace` passes for every Core ML trace (rounding bounds of the
  backend precision);
- max |logit difference| vs the float32 reference, and predicted-class agreement;
- median latency of the `predict` function.

    python spikes/ane_feasibility/parity.py OUT_DIR [N]
"""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import coremltools as ct

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from coreml_engine import CoreMLEngine  # noqa: E402
from export import VARIANTS  # noqa: E402

from nnlab.backends.numpy_reference import ReferenceEngine  # noqa: E402
from nnlab.inference import InferenceSession, array_input, snapshot_from_params, verify_trace  # noqa: E402


def latency_us(package: str, batch: int, layout: str, units, repeats=300) -> float:
    model = ct.models.MLModel(package, compute_units=units, function_name="predict")
    name = "x"
    shape = (batch, 784) if layout == "linear" else (batch, 784, 1, 1)
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    for _ in range(20):
        model.predict({name: x})
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model.predict({name: x})
        times.append((time.perf_counter_ns() - start) / 1e3)
    return statistics.median(times)


def main(out: Path, n: int) -> None:
    weights = np.load(out / "weights.npz")
    model = snapshot_from_params({k: weights[k] for k in weights.files}, provenance={"source": "spike"})
    reference = InferenceSession(ReferenceEngine(model), retain=0)
    rng = np.random.default_rng(7)
    inputs = [rng.random((1, 784), dtype=np.float32) for _ in range(n)]
    ref_traces = [reference.run(array_input(x)) for x in inputs]
    report = {}
    for name, (layout, precision, batch) in VARIANTS.items():
        package = str(out / f"{name}.mlpackage")
        engine = CoreMLEngine(model, package, batch=batch, layout=layout,
                              precision="float16" if precision == "fp16" else "float32")
        session = InferenceSession(engine, retain=0)
        failures, logit_error, agree = 0, 0.0, 0
        worst = None
        for x, ref in zip(inputs, ref_traces):
            trace = session.run(array_input(x))
            verification = verify_trace(trace, model)
            if not verification.passed:
                failures += 1
                worst = [(c.stage, c.max_error, c.bound) for c in verification.failures]
            logit_error = max(logit_error, float(np.abs(trace.values("z3").astype(np.float64)
                                                        - ref.values("z3")).max()))
            agree += int(trace.predicted_class == ref.predicted_class)
        report[name] = {
            "verify_failures": failures, "example_failure": worst,
            "max_abs_logit_diff_vs_fp32_reference": logit_error,
            "class_agreement": f"{agree}/{n}",
            "predict_latency_us_cpu_and_ne": latency_us(package, batch, layout, ct.ComputeUnit.CPU_AND_NE),
            "predict_latency_us_cpu_only": latency_us(package, batch, layout, ct.ComputeUnit.CPU_ONLY),
        }
        print(name, json.dumps(report[name]), flush=True)
    numpy_us = []
    mlp_engine = ReferenceEngine(model)
    for x in inputs[:300]:
        start = time.perf_counter_ns()
        mlp_engine.run_model(x)
        numpy_us.append((time.perf_counter_ns() - start) / 1e3)
    report["numpy_reference_model_pass_us"] = statistics.median(numpy_us)
    print("numpy reference model pass (median µs):", report["numpy_reference_model_pass_us"])
    (out / "parity.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 200)
