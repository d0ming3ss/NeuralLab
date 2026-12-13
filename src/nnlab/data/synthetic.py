"""Deterministic synthetic classification generators.

Both generators take an explicit `np.random.Generator` and use no other source
of randomness. Both return `(X, y)` with `X` of shape (N, D) in the requested
float dtype and `y` of shape (N,) in int64. Samples are ordered by class;
putting them in random order is the splitter's job (`nnlab.data.dataset`).

Classes are balanced: every class gets N // C samples and the first N % C
classes get one more.

Changing what either generator draws changes existing datasets, so it requires
raising GENERATOR_VERSIONS.
"""

import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

DTYPES: Final = ("float32", "float64")
GENERATOR_VERSIONS: Final = MappingProxyType({"gaussian_blobs": 1, "spirals": 1})
SPIRAL_TURNS: Final = 1.5
# Arms start away from the origin, where all classes would otherwise meet.
SPIRAL_MIN_RADIUS: Final = 0.05


class DataError(ValueError):
    """A data setting or array does not satisfy the data layer's contract."""


# --- argument checks ------------------------------------------------------


def require_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise DataError(f"{name} must be an integer, got {type(value).__name__} {value!r}")
    if value < minimum:
        raise DataError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def require_float(value: Any, name: str) -> float:
    """A finite real number; the caller checks its range."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DataError(f"{name} must be a number, got {type(value).__name__} {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise DataError(f"{name} must be finite, got {value}")
    return value


def _check_common(
    rng: Any, num_samples: Any, num_classes: Any, noise: Any, dtype: Any
) -> tuple[int, int, float]:
    if not isinstance(rng, np.random.Generator):
        raise DataError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    num_classes = require_int(num_classes, "data.num_classes", minimum=2)
    num_samples = require_int(num_samples, "data.num_samples", minimum=num_classes)
    noise = require_float(noise, "data.noise")
    if noise < 0:
        raise DataError(f"data.noise must be >= 0, got {noise}")
    if dtype not in DTYPES:
        raise DataError(f"data.dtype must be one of {list(DTYPES)}, got {dtype!r}")
    return num_samples, num_classes, noise


def _cast(X: NDArray[np.float64], dtype: str) -> NDArray[np.floating]:
    with np.errstate(over="ignore"):
        result = X.astype(dtype)
    if not np.isfinite(result).all():
        raise DataError(
            f"generated features are not finite in {dtype}; reduce data.noise or data.separation"
        )
    return result


# --- generators -----------------------------------------------------------


def class_counts(num_samples: int, num_classes: int) -> NDArray[np.int64]:
    """Balanced class sizes: they differ by at most one and sum to `num_samples`."""
    base, extra = divmod(num_samples, num_classes)
    counts = np.full(num_classes, base, dtype=np.int64)
    counts[:extra] += 1
    return counts


def _blob_centres(
    rng: np.random.Generator, num_features: int, num_classes: int, separation: float
) -> NDArray[np.float64]:
    """Class centres of shape (C, D), centred on the origin.

    D >= C: a randomly rotated regular simplex; every pair of centres is exactly
    `separation` apart.
    D < C: that is impossible, so the centres are distinct random points of an
    integer grid with spacing `separation`; every pair is at least that far apart.
    """
    if num_features >= num_classes:
        q, _ = np.linalg.qr(rng.standard_normal((num_features, num_classes)))
        centres = q.T * (separation / math.sqrt(2.0))
    else:
        levels = 2
        while levels**num_features < num_classes:
            levels += 1
        points: dict[tuple[int, ...], None] = {}  # insertion-ordered set
        while len(points) < num_classes:
            points[tuple(rng.integers(0, levels, size=num_features).tolist())] = None
        centres = np.array(list(points), dtype=np.float64) * separation
    return centres - centres.mean(axis=0)


def gaussian_blobs(
    rng: np.random.Generator,
    *,
    num_samples: int,
    num_features: int,
    num_classes: int,
    noise: float,
    separation: float,
    dtype: str = "float32",
) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
    """Isotropic Gaussian clusters with standard deviation `noise`.

    `separation` is the minimum distance between class centres (see
    `_blob_centres`). With `noise=0` all samples of a class are identical.
    """
    num_samples, num_classes, noise = _check_common(rng, num_samples, num_classes, noise, dtype)
    num_features = require_int(num_features, "data.num_features", minimum=1)
    separation = require_float(separation, "data.separation")
    if separation <= 0:
        raise DataError(f"data.separation must be > 0, got {separation}")

    y = np.repeat(np.arange(num_classes, dtype=np.int64), class_counts(num_samples, num_classes))
    with np.errstate(over="ignore", invalid="ignore"):  # `_cast` rejects non-finite results
        centres = _blob_centres(rng, num_features, num_classes, separation)
        X = centres[y] + noise * rng.standard_normal((num_samples, num_features))
    return _cast(X, dtype), y


def spirals(
    rng: np.random.Generator,
    *,
    num_samples: int,
    num_classes: int,
    noise: float,
    dtype: str = "float32",
) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
    """Interleaved two-dimensional spiral arms, one per class.

    A sample of class c draws r uniformly from [SPIRAL_MIN_RADIUS, 1) and lies at
    radius r and angle 2*pi * (SPIRAL_TURNS * r + c / C), plus Gaussian noise of
    standard deviation `noise` on each coordinate.
    """
    num_samples, num_classes, noise = _check_common(rng, num_samples, num_classes, noise, dtype)

    y = np.repeat(np.arange(num_classes, dtype=np.int64), class_counts(num_samples, num_classes))
    radius = rng.uniform(SPIRAL_MIN_RADIUS, 1.0, size=num_samples)
    angle = 2.0 * math.pi * (SPIRAL_TURNS * radius + y / num_classes)
    with np.errstate(over="ignore", invalid="ignore"):
        X = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        X += noise * rng.standard_normal((num_samples, 2))
    return _cast(X, dtype), y
