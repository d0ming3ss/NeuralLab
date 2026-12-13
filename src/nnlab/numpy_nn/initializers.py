"""Parameter initialization. Randomness always comes from an explicit generator."""

import numpy as np
from numpy.typing import DTypeLike

from nnlab.numpy_nn.activations import Array


def he_normal(
    fan_in: int, fan_out: int, rng: np.random.Generator, dtype: DTypeLike = np.float32
) -> Array:
    """He normal weights of shape (fan_in, fan_out): W ~ N(0, 2 / fan_in).

    Samples are drawn in float64 and then cast, so one seed gives the same
    weights (up to rounding) in float32 and float64.
    """
    std = np.sqrt(2.0 / fan_in)
    return (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)


def zeros(size: int, dtype: DTypeLike = np.float32) -> Array:
    """Zero bias vector of shape (size,)."""
    return np.zeros(size, dtype=dtype)
