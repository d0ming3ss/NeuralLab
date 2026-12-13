"""Activation functions. All are pure functions that preserve the input dtype."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


def relu(z: Array) -> Array:
    """ReLU(z) = max(0, z), elementwise."""
    return np.maximum(z, 0)


def relu_derivative(z: Array) -> Array:
    """dReLU/dz = 1 where z > 0, else 0. The derivative at z == 0 is defined as 0."""
    return (z > 0).astype(z.dtype)


def log_softmax(z: Array) -> Array:
    """log softmax(z) over the last axis, via the log-sum-exp trick.

    With m = max_k z_k:
        log p_k = (z_k - m) - log sum_j exp(z_j - m)
    Every exponent is <= 0, so exp cannot overflow, and the sum is >= 1,
    so the logarithm is always finite.
    """
    shifted = z - np.max(z, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def softmax(z: Array) -> Array:
    """softmax(z)_k = exp(z_k) / sum_j exp(z_j) over the last axis, overflow-safe."""
    exp = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)
