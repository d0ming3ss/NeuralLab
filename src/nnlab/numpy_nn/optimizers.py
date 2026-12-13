"""SGD and Adam. Both update parameter arrays in place."""

import numpy as np

from nnlab.numpy_nn.activations import Array

Params = dict[str, Array]


def _check_learning_rate(learning_rate: float) -> None:
    if not (np.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError(f"learning_rate must be positive and finite, got {learning_rate}")


def _check_match(params: Params, grads: Params) -> None:
    """Validate everything before any update, so a failed step changes nothing."""
    if params.keys() != grads.keys():
        raise ValueError(f"parameter and gradient names differ: {sorted(params)} vs {sorted(grads)}")
    for name, value in params.items():
        if grads[name].shape != value.shape:
            raise ValueError(f"gradient shape for {name} is {grads[name].shape}, not {value.shape}")


class SGD:
    """Plain gradient descent: theta <- theta - lr * g."""

    def __init__(self, learning_rate: float = 0.1) -> None:
        _check_learning_rate(learning_rate)
        self.learning_rate = learning_rate

    def step(self, params: Params, grads: Params) -> None:
        _check_match(params, grads)
        for name, value in params.items():
            value -= self.learning_rate * grads[name]


class Adam:
    """Adam (Kingma & Ba, 2015) with bias correction.

        m <- beta1 * m + (1 - beta1) * g
        v <- beta2 * v + (1 - beta2) * g^2
        theta <- theta - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

    State (m, v, t) belongs to one parameter set. Use `reset` before reusing
    the optimizer on another model.
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        _check_learning_rate(learning_rate)
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError(f"betas must lie in [0, 1), got {beta1}, {beta2}")
        if not eps > 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.m: Params = {}
        self.v: Params = {}

    def step(self, params: Params, grads: Params) -> None:
        _check_match(params, grads)
        if self.t == 0:
            self.m = {name: np.zeros_like(value) for name, value in params.items()}
            self.v = {name: np.zeros_like(value) for name, value in params.items()}
        elif self.m.keys() != params.keys() or any(
            self.m[name].shape != value.shape for name, value in params.items()
        ):
            raise ValueError("parameters do not match the optimizer state; call reset()")

        self.t += 1
        bias1 = 1 - self.beta1**self.t
        bias2 = 1 - self.beta2**self.t
        for name, value in params.items():
            grad = grads[name]
            m, v = self.m[name], self.v[name]
            m *= self.beta1
            m += (1 - self.beta1) * grad
            v *= self.beta2
            v += (1 - self.beta2) * grad**2
            value -= self.learning_rate * (m / bias1) / (np.sqrt(v / bias2) + self.eps)
