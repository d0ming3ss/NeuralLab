"""Independent verification of a trace against its model, in float64.

`verify_trace` recomputes every stage from the trace's own observed inputs and
the model's parameters and checks the observed outputs against a rigorous
rounding bound. Each layer is checked locally (z_l from the observed a_(l-1)),
so a fault is attributed to the stage where it happens. This is a check, not a
second source of values: nothing it computes is put into a trace.

Bounds (u = unit roundoff of the backend precision, γ_k = k·u / (1 − k·u)):
- model input   a0 == input (after preprocessing) as the backend precision represents
                it: exactly the cast, or (narrower precision) representable and within
                half an ulp — only the rounding of exact ties may differ
- linear        |z − (a·W + b)| ≤ γ_(n+2) · (|a|·|W| + |b|) + tiny, n = fan-in;
                n + 2 also covers rounding the float64 parameters / FMA paths
- relu          a == max(z, 0), exactly
- softmax       |p − softmax64(z)| ≤ 32·u, rows sum to 1 within C·4·u
- argmax        prediction == first argmax of z; ranking == stable descending order of z
Unavailable tensors are reported as not checked, never as passed.
"""

import dataclasses
from typing import Final

import numpy as np

from nnlab.inference.model import ModelSnapshot
from nnlab.inference.trace import InferenceTrace, TraceError

_TINY: Final = 1e-30


@dataclasses.dataclass(frozen=True)
class Check:
    stage: str
    passed: bool | None          # None: not checked (a value was unavailable)
    max_error: float | None = None
    bound: float | None = None
    note: str = ""


@dataclasses.dataclass(frozen=True)
class Verification:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        """True when every check that could run passed and at least one ran."""
        ran = [c for c in self.checks if c.passed is not None]
        return bool(ran) and all(c.passed for c in ran)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.passed is False)

    @property
    def unchecked(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.passed is None)


def _unit_roundoff(precision: str) -> float:
    try:
        return float(np.finfo(np.dtype(precision)).eps) / 2
    except TypeError:
        raise TraceError(f"unknown backend precision {precision!r}") from None


def _get(trace: InferenceTrace, tensor_id: str) -> np.ndarray | None:
    record = trace.tensors.get(tensor_id)
    return None if record is None or record.data is None else record.data


def _check_model_input(source: np.ndarray, a0: np.ndarray, precision: str) -> Check:
    """a0 must be the input as the engine's precision represents it.

    Equal to the input cast to the precision (NumPy rounds ties to even) passes.
    Otherwise, when the precision is narrower than the input, a0 must still be a
    correctly rounded value: representable in the precision and within half a
    unit in the last place of the input. Only the tie rule may differ (the Neural
    Engine rounds exact ties away from zero, NumPy to even).
    """
    if source.shape != a0.shape:
        return Check("model.input", False, note=f"a0 has shape {a0.shape}, input {source.shape}")
    dtype = np.dtype(precision)
    if np.array_equal(source.astype(dtype).astype(a0.dtype), a0):
        return Check("model.input", True)
    if not np.issubdtype(source.dtype, np.floating) or dtype.itemsize >= source.dtype.itemsize:
        return Check("model.input", False, note="a0 differs from the preprocessed input")
    representable = np.array_equal(a0.astype(dtype).astype(a0.dtype), a0)
    x = source.astype(np.float64)
    half_ulp = np.spacing(np.abs(source.astype(dtype))).astype(np.float64) / 2
    error = np.abs(a0.astype(np.float64) - x)
    ok = representable and bool((error <= half_ulp).all())
    return Check("model.input", ok, float(error.max()), float(half_ulp.max()),
                 "correctly rounded; exact ties rounded differently from NumPy" if ok
                 else "a0 is not the input rounded to the backend precision")


def verify_trace(trace: InferenceTrace, model: ModelSnapshot) -> Verification:
    if trace.model_id != model.model_id:
        raise TraceError("the trace was not made with this model")
    u = _unit_roundoff(trace.backend["precision"])
    checks: list[Check] = []

    # model input: the engine computed with the input it was given
    preprocessed = [s for s in trace.stages if s.kind == "model_input"]
    if preprocessed:
        source, a0 = _get(trace, preprocessed[0].inputs[0]), _get(trace, "a0")
        if source is None or a0 is None:
            checks.append(Check("model.input", None, note="input or a0 unavailable"))
        else:
            checks.append(_check_model_input(source, a0, trace.backend["precision"]))

    last = model.num_layers
    for layer in range(1, last + 1):
        a, z = _get(trace, f"a{layer - 1}"), _get(trace, f"z{layer}")
        if f"z{layer}" not in trace.tensors:
            continue  # not executed yet (incomplete trace)
        if a is None or z is None:
            checks.append(Check(f"L{layer}.linear", None, note="input or output unavailable"))
        else:
            weight = model.params[f"W{layer}"].astype(np.float64)
            bias = model.params[f"b{layer}"].astype(np.float64)
            a64 = a.astype(np.float64)
            exact = a64 @ weight + bias
            scale = np.abs(a64) @ np.abs(weight) + np.abs(bias)
            k = weight.shape[0] + 2
            gamma = k * u / (1 - k * u)
            bound = gamma * scale + _TINY
            error = np.abs(z.astype(np.float64) - exact)
            ok = z.shape == exact.shape and bool((error <= bound).all())
            checks.append(Check(f"L{layer}.linear", ok, float(error.max()), float(bound.max())))
        if layer < last and f"a{layer}" in trace.tensors:
            out = _get(trace, f"a{layer}")
            if z is None or out is None:
                checks.append(Check(f"L{layer}.relu", None, note="input or output unavailable"))
            else:
                ok = out.shape == z.shape and np.array_equal(out, np.maximum(z, 0))
                checks.append(Check(f"L{layer}.relu", bool(ok),
                                    float(np.abs(out.astype(np.float64)
                                                 - np.maximum(z, 0).astype(np.float64)).max())
                                    if out.shape == z.shape else None))

    logits = _get(trace, f"z{last}")
    probabilities = _get(trace, "probabilities")
    if "probabilities" in trace.tensors:
        if logits is None or probabilities is None:
            checks.append(Check("post.softmax", None, note="logits or probabilities unavailable"))
        else:
            z64 = logits.astype(np.float64)
            e = np.exp(z64 - z64.max(axis=1, keepdims=True))
            expected = e / e.sum(axis=1, keepdims=True)
            error = float(np.abs(probabilities.astype(np.float64) - expected).max())
            row = float(np.abs(probabilities.astype(np.float64).sum(axis=1) - 1).max())
            bound = 32 * u
            row_bound = logits.shape[1] * 4 * u
            ok = error <= bound and row <= row_bound
            checks.append(Check("post.softmax", ok, error, bound,
                                f"row-sum error {row:.3g} (bound {row_bound:.3g})"))
    if "prediction" in trace.tensors:
        prediction, ranking = _get(trace, "prediction"), _get(trace, "ranking")
        if logits is None or prediction is None or ranking is None:
            checks.append(Check("post.argmax", None, note="a value is unavailable"))
        else:
            ok = (np.array_equal(prediction, np.argmax(logits, axis=1))
                  and np.array_equal(ranking, np.argsort(-logits, axis=1, kind="stable")))
            checks.append(Check("post.argmax", bool(ok)))
    return Verification(tuple(checks))
