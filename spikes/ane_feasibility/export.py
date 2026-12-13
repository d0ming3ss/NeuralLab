"""Phase 2C spike: export a 784-128-64-10 MLP to Core ML in several layouts.

FEASIBILITY CODE — not a product contract. Question answered: can the MLP's layers
execute on the Apple Neural Engine, and can intermediate values be exposed?

Each variant is one .mlpackage with two functions sharing the same weights:
  predict  -> logits only
  trace    -> a0 (the input as the model sees it), z1, a1, z2, a2, z3
Variants:
  linear_fp16  input (1, 784);       mb.linear per layer;          float16 compute
  linear_fp16_b8  as linear_fp16 with a fixed batch of 8 rows
  conv_fp16    input (1, 784, 1, 1); 1x1 mb.conv per layer (NCHW); float16 compute
  linear_fp32  input (1, 784);       mb.linear per layer;          float32 compute (control:
               the ANE computes in float16, so this should not be placed on it)

Weights: an MLP built by nnlab (He init, seed 2026) with non-zero random biases,
saved next to the models as weights.npz so other scripts can rebuild the
reference model. Accuracy is irrelevant here; placement and parity are the question.

    python spikes/ane_feasibility/export.py OUT_DIR
"""

import shutil
import sys
from pathlib import Path

import numpy as np

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nnlab.numpy_nn.model import MLP  # noqa: E402

SIZES = (784, 128, 64, 10)
SEED = 2026
TARGET = ct.target.macOS15


def make_params():
    params = dict(MLP(SIZES, rng=SEED).params)
    rng = np.random.default_rng(SEED + 1)
    for layer in range(1, 4):
        params[f"b{layer}"] = (0.1 * rng.standard_normal(SIZES[layer])).astype(np.float32)
    return params


def build(params, layout: str, outputs: str, batch: int = 1):
    """MIL program. layout: 'linear' or 'conv'; outputs: 'predict' or 'trace'."""
    shape = (batch, SIZES[0]) if layout == "linear" else (batch, SIZES[0], 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp32)], opset_version=TARGET)
    def program(x):
        values = {"a0": mb.identity(x=x, name="a0")} if outputs == "trace" else {}
        a = x
        for layer in range(1, 4):
            w, b = params[f"W{layer}"], params[f"b{layer}"]  # W: (in, out)
            if layout == "linear":
                z = mb.linear(x=a, weight=np.ascontiguousarray(w.T), bias=b, name=f"z{layer}")
            else:
                z = mb.conv(x=a, weight=np.ascontiguousarray(w.T)[:, :, None, None], bias=b,
                            name=f"z{layer}")
            values[f"z{layer}"] = z
            if layer < 3:
                a = mb.relu(x=z, name=f"a{layer}")
                values[f"a{layer}"] = a
        if outputs == "predict":
            return z
        return tuple(values[k] for k in ("a0", "z1", "a1", "z2", "a2", "z3"))

    return program


def convert(params, layout, outputs, precision, batch=1):
    return ct.convert(
        build(params, layout, outputs, batch),
        convert_to="mlprogram",
        minimum_deployment_target=TARGET,
        compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
        skip_model_load=True,
    )


# name: (layout, precision, fixed batch size)
VARIANTS = {"linear_fp16": ("linear", "fp16", 1), "conv_fp16": ("conv", "fp16", 1),
            "linear_fp32": ("linear", "fp32", 1), "linear_fp16_b8": ("linear", "fp16", 8)}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    params = make_params()
    np.savez(out / "weights.npz", **params)
    for name, (layout, precision, batch) in VARIANTS.items():
        parts = {}
        for function in ("predict", "trace"):
            path = out / f"{name}.{function}.mlpackage"
            shutil.rmtree(path, ignore_errors=True)
            convert(params, layout, function, precision, batch).save(str(path))
            parts[function] = path
        descriptor = MultiFunctionDescriptor()
        for function, path in parts.items():
            descriptor.add_function(str(path), src_function_name="main", target_function_name=function)
        descriptor.default_function_name = "predict"
        target = out / f"{name}.mlpackage"
        shutil.rmtree(target, ignore_errors=True)
        save_multifunction(descriptor, str(target))
        for path in parts.values():
            shutil.rmtree(path)
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
        print(f"{name:12s} -> {target.name}  ({size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
