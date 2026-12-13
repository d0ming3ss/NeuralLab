"""Fully connected ReLU network with manual forward and backward passes.

Batch-first convention. For layer l = 1..L, with A0 = X of shape (N, in):
    Zl = A(l-1) @ Wl + bl          Wl: (n(l-1), nl), bl: (nl,)
    Al = ReLU(Zl)                  for l < L
The output ZL are logits; no activation is applied to them.
"""

from collections import namedtuple
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import DTypeLike, NDArray

from nnlab.numpy_nn import activations, losses
from nnlab.numpy_nn.activations import Array
from nnlab.numpy_nn.initializers import he_normal, zeros

DEFAULT_LAYER_SIZES = (784, 128, 64, 10)

ForwardTrace = namedtuple("ForwardTrace", ["inputs", "pre_activations"])
ForwardTrace.__doc__ = """The arrays of one forward pass (D18).

inputs:          (A0, A1, ..., A(L-1)); A0 is the validated input cast to the
                 model dtype, Al = ReLU(Zl) for l < L.
pre_activations: (Z1, ..., ZL); ZL are the logits.
These are the very arrays `forward` computes; nothing is recomputed.
"""


class MLP:
    """Multilayer perceptron.

    Attributes:
        params: "W1", "b1", ..., "WL", "bL". Optimizers update these in place.
        grads: same keys and shapes, filled by `backward`.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int] = DEFAULT_LAYER_SIZES,
        *,
        rng: np.random.Generator | int,
        dtype: DTypeLike = np.float32,
    ) -> None:
        """`rng` is a seed or a Generator; it is required, so no run is unseeded."""
        if len(layer_sizes) < 2 or any(n < 1 for n in layer_sizes):
            raise ValueError(f"layer_sizes needs at least two positive sizes, got {layer_sizes}")
        if rng is None:
            raise TypeError("rng must be a seed or a numpy Generator, not None")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, got {self.dtype}")

        rng = np.random.default_rng(rng)  # returns a Generator argument unchanged
        self.layer_sizes = tuple(layer_sizes)
        self.num_layers = len(self.layer_sizes) - 1
        self.params: dict[str, Array] = {}
        for layer, (fan_in, fan_out) in enumerate(
            zip(self.layer_sizes[:-1], self.layer_sizes[1:]), start=1
        ):
            self.params[f"W{layer}"] = he_normal(fan_in, fan_out, rng, self.dtype)
            self.params[f"b{layer}"] = zeros(fan_out, self.dtype)
        self.grads: dict[str, Array] = {}
        self._cache: tuple[list[Array], list[Array]] | None = None

    @classmethod
    def from_params(cls, params: Mapping[str, Array], *, dtype: DTypeLike = np.float32) -> "MLP":
        """A model with the given parameters and no random initialization (D18).

        `params` must hold exactly W1, b1, ..., WL, bL with chained shapes
        Wl: (n(l-1), nl), bl: (nl,), all of dtype `dtype` (no silent casts) and
        finite. The arrays are copied, so the model shares no memory with them.
        """
        dtype = np.dtype(dtype)
        if dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, got {dtype}")
        if not isinstance(params, Mapping):
            raise TypeError(f"params must be a mapping, got {type(params).__name__}")
        num_layers = len(params) // 2
        expected = {f"{kind}{layer}" for layer in range(1, num_layers + 1) for kind in "Wb"}
        if num_layers < 1 or set(params) != expected:
            raise ValueError(f"params must hold W1, b1, ..., WL, bL; got {sorted(params)}")

        sizes = []
        for layer in range(1, num_layers + 1):
            weight, bias = params[f"W{layer}"], params[f"b{layer}"]
            for name, array, ndim in ((f"W{layer}", weight, 2), (f"b{layer}", bias, 1)):
                if not isinstance(array, np.ndarray) or array.ndim != ndim or 0 in array.shape:
                    raise ValueError(f"{name} must be a non-empty {ndim}-D numpy array")
                if array.dtype != dtype:
                    raise TypeError(f"{name} has dtype {array.dtype}, expected {dtype}")
                if not np.isfinite(array).all():
                    raise ValueError(f"{name} contains NaN or infinity")
            if layer == 1:
                sizes.append(weight.shape[0])
            elif weight.shape[0] != sizes[-1]:
                raise ValueError(f"W{layer} has {weight.shape[0]} rows, expected {sizes[-1]}")
            if bias.shape != (weight.shape[1],):
                raise ValueError(f"b{layer} must have shape ({weight.shape[1]},), got {bias.shape}")
            sizes.append(weight.shape[1])

        model = cls.__new__(cls)
        model.dtype = dtype
        model.layer_sizes = tuple(int(n) for n in sizes)
        model.num_layers = num_layers
        model.params = {name: np.array(params[name], dtype=dtype, copy=True, order="C")
                        for layer in range(1, num_layers + 1) for name in (f"W{layer}", f"b{layer}")}
        model.grads = {}
        model._cache = None
        return model

    def _check_input(self, x: Array) -> Array:
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"input must have shape (N, {self.layer_sizes[0]}) with N >= 1, got {x.shape}"
            )
        # Rejecting integers catches raw, unscaled uint8 pixels.
        if not np.issubdtype(x.dtype, np.floating):
            raise TypeError(f"input must be floating point, got dtype {x.dtype}")
        # NaN or infinity would propagate to NaN logits, and argmax would then
        # silently report class 0.
        if not np.isfinite(x).all():
            raise ValueError("input contains NaN or infinity")
        # A finite value can still overflow to infinity in a narrower dtype.
        # The warning is silenced because the check below reports it.
        with np.errstate(over="ignore"):
            x = x.astype(self.dtype, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("input contains NaN or infinity")
        return x

    def _propagate(self, x: Array) -> tuple[list[Array], list[Array]]:
        """Return layer inputs [A0..A(L-1)] and pre-activations [Z1..ZL]."""
        inputs = [self._check_input(x)]
        pre_activations: list[Array] = []
        for layer in range(1, self.num_layers + 1):
            z = inputs[-1] @ self.params[f"W{layer}"] + self.params[f"b{layer}"]
            pre_activations.append(z)
            if layer < self.num_layers:
                inputs.append(activations.relu(z))
        return inputs, pre_activations

    def forward(self, x: Array) -> Array:
        """Return logits of shape (N, out) and cache intermediates for `backward`."""
        self._cache = self._propagate(x)
        return self._cache[1][-1]

    def logits(self, x: Array) -> Array:
        """Return logits of shape (N, out) like `forward`, without touching the backward cache."""
        return self._propagate(x)[1][-1]

    def forward_trace(self, x: Array) -> ForwardTrace:
        """Every layer input and pre-activation of one forward pass, without touching the
        backward cache (D18). Logits are `pre_activations[-1]`, bit-identical to `logits(x)`.

        A0 may be `x` itself when it already has the model dtype; callers that
        keep the arrays must not modify `x` afterwards.
        """
        inputs, pre_activations = self._propagate(x)
        return ForwardTrace(tuple(inputs), tuple(pre_activations))

    def backward(self, dlogits: Array) -> dict[str, Array]:
        """Backpropagate dL/dZL through the most recent `forward` call.

        Starting with D_L = dlogits, for l = L..1:
            dL/dWl = A(l-1).T @ Dl
            dL/dbl = sum over the batch of Dl
            D(l-1) = (Dl @ Wl.T) * ReLU'(Z(l-1))
        Averaging over the batch is already contained in dlogits.

        The cache is consumed, so each backward needs its own forward. The
        input batch is not copied: do not modify it between the two calls.
        """
        if self._cache is None:
            raise RuntimeError("backward() requires a preceding forward() call")
        inputs, pre_activations = self._cache
        if dlogits.shape != pre_activations[-1].shape:
            raise ValueError(
                f"dlogits must have shape {pre_activations[-1].shape}, got {dlogits.shape}"
            )

        delta = dlogits.astype(self.dtype, copy=False)
        grads: dict[str, Array] = {}
        for layer in range(self.num_layers, 0, -1):
            grads[f"W{layer}"] = inputs[layer - 1].T @ delta
            grads[f"b{layer}"] = delta.sum(axis=0)
            if layer > 1:
                mask = activations.relu_derivative(pre_activations[layer - 2])
                delta = (delta @ self.params[f"W{layer}"].T) * mask
        self.grads = grads
        self._cache = None
        return grads

    def loss_and_gradients(self, x: Array, labels: NDArray[np.integer]) -> float:
        """Forward pass, mean cross-entropy, backward pass. Gradients go to `grads`."""
        logits = self.forward(x)
        loss = losses.cross_entropy(logits, labels)
        self.backward(losses.cross_entropy_grad(logits, labels))
        return loss

    def predict_proba(self, x: Array) -> Array:
        """Class probabilities, shape (N, out). Does not touch the backward cache."""
        return activations.softmax(self._propagate(x)[1][-1])

    def predict(self, x: Array) -> NDArray[np.intp]:
        """Most likely class per sample, shape (N,). Softmax is not needed for argmax."""
        return np.argmax(self._propagate(x)[1][-1], axis=1)
