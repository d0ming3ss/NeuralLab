"""Derived values: computed after a run from observed values, never shown as model outputs.

`neuron_contributions` answers "what made neuron j of layer l take its value":

    contribution[i] = a(l-1)[i] · Wl[i, j]          (derived, model dtype)
    z_l[j] (observed) = Σ_i contribution[i] + bl[j]  up to floating-point rounding

The residual Σ contribution + b − z (computed in float64) is reported with the
values, so a viewer can show how exactly the decomposition reproduces the
observed pre-activation. It is non-zero only through rounding: the model's
matrix product sums in a different order and precision.
"""

import dataclasses

import numpy as np

from nnlab.inference.model import ModelSnapshot
from nnlab.inference.trace import DERIVED, InferenceTrace, TensorRecord, TraceError


@dataclasses.dataclass(frozen=True)
class Contributions:
    record: TensorRecord        # the derived tensor, shape (fan_in,)
    bias: float                 # bl[j]
    observed: float             # z_l[j] as recorded in the trace
    residual: float             # Σ contribution + bias − observed, in float64


def neuron_contributions(trace: InferenceTrace, model: ModelSnapshot, layer: int, neuron: int,
                         *, sample: int = 0) -> Contributions:
    """Per-input contributions to pre-activation z_layer[neuron] of one sample."""
    if trace.model_id != model.model_id:
        raise TraceError("the trace was not made with this model")
    if isinstance(layer, bool) or not isinstance(layer, int) or not 1 <= layer <= model.num_layers:
        raise ValueError(f"layer must be in 1..{model.num_layers}, got {layer!r}")
    width = model.layer_sizes[layer]
    if isinstance(neuron, bool) or not isinstance(neuron, int) or not 0 <= neuron < width:
        raise ValueError(f"neuron must be in [0, {width}), got {neuron!r}")
    inputs = trace.values(f"a{layer - 1}")
    z = trace.values(f"z{layer}")
    if not 0 <= sample < inputs.shape[0]:
        raise ValueError(f"sample must be in [0, {inputs.shape[0]}), got {sample!r}")
    weights = model.params[f"W{layer}"][:, neuron]
    values = inputs[sample] * weights
    bias = float(model.params[f"b{layer}"][neuron])
    observed = float(z[sample, neuron])
    residual = float(values.astype(np.float64).sum() + bias - observed)
    record = TensorRecord(
        id=f"contrib.L{layer}.n{neuron}.s{sample}", role="derived", availability=DERIVED,
        shape=None, dtype=None, data=values,
        formula=f"a{layer - 1}[{sample}, i] * W{layer}[i, {neuron}]",
        sources=(f"a{layer - 1}", f"W{layer}"),
    )
    return Contributions(record=record, bias=bias, observed=observed, residual=residual)
