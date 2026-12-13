"""Fully connected ReLU network with manual forward and backward passes.

Batch-first convention. For layer l = 1..L, with A0 = X of shape (N, in):
    Zl = A(l-1) @ Wl + bl          Wl: (n(l-1), nl), bl: (nl,)
    Al = ReLU(Zl)                  for l < L
The output ZL are logits; no activation is applied to them.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import DTypeLike, NDArray

from nnlab.numpy_nn import activations, losses
from nnlab.numpy_nn.activations import Array
from nnlab.numpy_nn.initializers import he_normal, zeros

DEFAULT_LAYER_SIZES = (784, 128, 64, 10)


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
