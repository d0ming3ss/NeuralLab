"""Core ML export of an inference model (D24) and a Python Core ML engine for parity.

The ML program (MIL builder, opset macOS15):
- input `x`: (BATCH, n0) float32;
- per layer: `linear` with weight W^T and bias b, ReLU on hidden layers;
- function "predict" returns z_L; function "trace" returns a0 (the input as the
  float16 program sees it), z1, a1, ..., z_L, all as float32 outputs;
- compute precision float16. Both functions share one weight file.

The Python engine runs the "trace" function through coremltools with compute
units CPU_AND_NE. It exists for parity checks only; the app runs the package
natively (D21). Rows beyond the real input are zero padding and are dropped;
each output row depends only on its own input row.
"""

import contextlib
import gc
import platform
import shutil
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from nnlab.export.manifest import BATCH, PACKAGE_DIR, ExportError
from nnlab.inference.model import ModelSnapshot
from nnlab.inference.session import ModelPass

MIN_TARGET = "macOS15"


def trace_outputs(num_layers: int) -> list[str]:
    names = ["a0"]
    for layer in range(1, num_layers + 1):
        names.append(f"z{layer}")
        if layer < num_layers:
            names.append(f"a{layer}")
    return names


def _program(model: ModelSnapshot, function: str):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    params = {k: np.asarray(v, dtype=np.float32) for k, v in model.params.items()}
    sizes = model.layer_sizes
    last = model.num_layers

    @mb.program(input_specs=[mb.TensorSpec(shape=(BATCH, sizes[0]), dtype=types.fp32)],
                opset_version=getattr(ct.target, MIN_TARGET))
    def program(x):
        values = {"a0": mb.identity(x=x, name="a0")}
        a = x
        for layer in range(1, last + 1):
            z = mb.linear(x=a, weight=np.ascontiguousarray(params[f"W{layer}"].T),
                          bias=params[f"b{layer}"], name=f"z{layer}")
            values[f"z{layer}"] = z
            if layer < last:
                a = mb.relu(x=z, name=f"a{layer}")
                values[f"a{layer}"] = a
        if function == "predict":
            return z
        return tuple(values[name] for name in trace_outputs(last))

    return program


@contextlib.contextmanager
def _converter_temporaries():
    """coremltools 9.0's converter leaves its weights TemporaryDirectory to the garbage
    collector, which warns when it cleans it up. Collect it here, without the warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        yield
        gc.collect()


def write_package(model: ModelSnapshot, target: Path) -> dict[str, list[dict[str, Any]]]:
    """model.mlpackage with the functions "predict" (default) and "trace"; returns the
    compute plan of each function.

    coremltools' MLComputePlan covers only a package's default function, so each
    function's plan is taken from its single-function package before the two are
    merged (the merge copies the programs unchanged). The Swift engine also records
    the plan of the merged package's "trace" function every time it loads it."""
    import coremltools as ct
    from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

    with tempfile.TemporaryDirectory(prefix=".nnlab-export-") as scratch:
        parts = {}
        for function in ("predict", "trace"):
            path = Path(scratch) / f"{function}.mlpackage"
            with _converter_temporaries():
                mlmodel = ct.convert(_program(model, function), convert_to="mlprogram",
                                     minimum_deployment_target=getattr(ct.target, MIN_TARGET),
                                     compute_precision=ct.precision.FLOAT16, skip_model_load=True)
                mlmodel.save(str(path))
                del mlmodel
            parts[function] = path
        plans = {function: compute_plan(path)["main"] for function, path in parts.items()}
        descriptor = MultiFunctionDescriptor()
        for function, path in parts.items():
            descriptor.add_function(str(path), src_function_name="main",
                                    target_function_name=function)
        descriptor.default_function_name = "predict"
        with _converter_temporaries():
            save_multifunction(descriptor, str(target))
    return plans


def compute_plan(package: Path) -> dict[str, list[dict[str, Any]]]:
    """MLComputePlan (CPU_AND_NE): preferred and supported devices of every operation of
    the package's default function (keyed by the program's function names; functions
    other than the default come back empty)."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    names = {"MLCPUComputeDevice": "CPU", "MLGPUComputeDevice": "GPU",
             "MLNeuralEngineComputeDevice": "ANE"}
    with tempfile.TemporaryDirectory(prefix=".nnlab-plan-") as scratch:
        compiled = ct.utils.compile_model(str(package), str(Path(scratch) / "m.mlmodelc"))
        plan = MLComputePlan.load_from_path(path=str(compiled),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        result = {}
        for name, function in plan.model_structure.program.functions.items():
            ops = []
            for op in function.block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is None:
                    continue
                ops.append({
                    "op": op.operator_name.split(".")[-1],
                    "outputs": [o.name for o in op.outputs],
                    "preferred": names.get(type(usage.preferred_compute_device).__name__, "?"),
                    "supported": sorted(names.get(type(d).__name__, "?")
                                        for d in usage.supported_compute_devices),
                })
            result[name] = ops
        return result


def plan_evidence(plan: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Device evidence from the plan: "planned" only if every op of both functions
    prefers the Neural Engine."""
    if set(plan) != {"predict", "trace"} or not all(plan.values()):
        return {"level": "requested", "detail": "Neural Engine requested; no complete compute plan"}
    devices = {op["preferred"] for ops in plan.values() for op in ops}
    if devices == {"ANE"}:
        return {"level": "planned",
                "detail": "MLComputePlan (cpuAndNeuralEngine): every operation of predict and "
                          "trace preferred on the Neural Engine"}
    return {"level": "requested",
            "detail": f"Neural Engine requested; MLComputePlan prefers {sorted(devices)}"}


class CoreMLPythonEngine:
    """The exported package's "trace" function, run by coremltools (parity only)."""

    def __init__(self, model: ModelSnapshot, package: Path, *, evidence: dict[str, str]):
        import coremltools as ct

        self.model = model
        self._ct = ct
        self._evidence = dict(evidence)
        self._outputs = trace_outputs(model.num_layers)
        self._mlmodel = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE,
                                          function_name="trace")

    def describe(self) -> dict[str, Any]:
        return {
            "name": "coreml-python-parity",
            "precision": "float16",
            "versions": {"coremltools": self._ct.__version__, "macos": platform.mac_ver()[0]},
            "function": "trace",
            "compute_units": "cpuAndNeuralEngine",
            "device_evidence": self._evidence,
            "model_pass": "single",
        }

    def run_model(self, x: np.ndarray) -> ModelPass:
        n = x.shape[0]
        if n > BATCH:
            raise ExportError(f"at most {BATCH} rows per call, got {n}")
        padded = np.zeros((BATCH, x.shape[1]), np.float32)
        padded[:n] = x
        start = time.perf_counter_ns()
        out = self._mlmodel.predict({"x": padded})
        duration = time.perf_counter_ns() - start
        tensors = {k: np.asarray(out[k], dtype=np.float32).reshape(BATCH, -1)[:n]
                   for k in self._outputs}
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=duration)

    def postprocess(self, logits: np.ndarray) -> dict[str, np.ndarray]:
        z = logits.astype(np.float64)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return {
            "probabilities": (e / e.sum(axis=1, keepdims=True)).astype(np.float32),
            "prediction": np.argmax(logits, axis=1).astype(np.int64),
            "ranking": np.argsort(-logits, axis=1, kind="stable").astype(np.int64),
        }


def build_package(model: ModelSnapshot, directory: Path) -> tuple[Path, dict[str, list[dict[str, Any]]]]:
    """The package in `directory` and the compute plan of its functions."""
    target = directory / PACKAGE_DIR
    if target.exists():
        shutil.rmtree(target)
    return target, write_package(model, target)
