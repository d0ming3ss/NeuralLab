"""Shared helpers for the backend tests. Small models, synthetic data, fixed seeds.

Imported by module name (tests/backends has no __init__.py); not a conftest, so
it cannot clash with tests/conftest.py."""

import copy

import numpy as np

from nnlab.backends.numpy_backend import NumpyBackend
from nnlab.training.config import OptimizerConfig
from nnlab.training.seeding import generator

LAYER_SIZES = (4, 8, 6, 3)


def optimizer_config(name: str = "adam", learning_rate: float | None = None) -> OptimizerConfig:
    if learning_rate is None:
        learning_rate = 0.01 if name == "adam" else 0.1
    return OptimizerConfig(name=name, learning_rate=learning_rate)


def make_backend(
    optimizer: str = "adam",
    *,
    learning_rate: float | None = None,
    layer_sizes=LAYER_SIZES,
    dtype: str = "float32",
    seed: int = 0,
) -> NumpyBackend:
    return NumpyBackend(
        layer_sizes=layer_sizes,
        dtype=dtype,
        optimizer=optimizer_config(optimizer, learning_rate),
        rng=generator(seed, "init"),
    )


def make_batch(n: int = 16, seed: int = 1, layer_sizes=LAYER_SIZES, dtype=np.float32):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, layer_sizes[0])).astype(dtype)
    y = rng.integers(0, layer_sizes[-1], size=n).astype(np.int64)
    return x, y


def snapshot(backend: NumpyBackend) -> dict:
    """Deep copy of everything that training or evaluation could change."""
    model, optimizer = backend._model, backend._optimizer
    return {
        "params": copy.deepcopy(model.params),
        "grads": copy.deepcopy(model.grads),
        "cache": copy.deepcopy(model._cache),
        # Data attributes only: tests may patch methods onto the instance.
        "optimizer": copy.deepcopy({k: v for k, v in vars(optimizer).items() if not callable(v)}),
        "failure": backend._failure,
    }


def assert_same(a, b, path="state"):
    """Bit-for-bit equality of nested dicts, lists, tuples and arrays."""
    assert type(a) is type(b), path
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert np.array_equal(a, b, equal_nan=True), path
        # Bitwise as well, so -0.0 vs 0.0 and NaN payloads also count as changes.
        assert a.tobytes() == b.tobytes(), path
    else:
        assert a == b, path


OPTIMIZERS = ("sgd", "adam")
