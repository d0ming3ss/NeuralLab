import math

import numpy as np
import pytest

from nnlab.data import DataError, class_counts, gaussian_blobs, spirals
from nnlab.data.synthetic import SPIRAL_MIN_RADIUS, SPIRAL_TURNS
from nnlab.training.seeding import RandomStreams

BLOBS = dict(num_samples=103, num_features=4, num_classes=3, noise=0.5, separation=3.0)
SPIRALS = dict(num_samples=103, num_classes=3, noise=0.05)
GENERATORS = [(gaussian_blobs, BLOBS), (spirals, SPIRALS)]


def data_rng(data_seed=0, seed=0):
    return RandomStreams(seed=seed, data_seed=data_seed).data()


def pairwise_distances(points):
    return [np.linalg.norm(a - b) for i, a in enumerate(points) for b in points[i + 1 :]]


def test_class_counts_are_balanced():
    assert class_counts(103, 3).tolist() == [35, 34, 34]
    assert class_counts(9, 3).tolist() == [3, 3, 3]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("generate, settings", GENERATORS)
def test_shape_dtype_balance_and_finiteness(generate, settings, dtype):
    X, y = generate(data_rng(), dtype=dtype, **settings)
    assert X.shape == (103, settings.get("num_features", 2)) and X.dtype == np.dtype(dtype)
    assert y.shape == (103,) and y.dtype == np.int64
    assert np.bincount(y).tolist() == [35, 34, 34]
    assert np.isfinite(X).all()


@pytest.mark.parametrize("generate, settings", GENERATORS)
def test_reproducible_and_driven_by_data_seed_only(generate, settings):
    X, y = generate(data_rng(data_seed=5, seed=1), **settings)
    same_X, same_y = generate(data_rng(data_seed=5, seed=999), **settings)
    np.testing.assert_array_equal(X, same_X)
    np.testing.assert_array_equal(y, same_y)
    other_X, _ = generate(data_rng(data_seed=6, seed=1), **settings)
    assert not np.array_equal(X, other_X)


@pytest.mark.parametrize("generate, settings", GENERATORS)
def test_global_random_state_is_not_used(generate, settings):
    before = np.random.get_state()[1].copy()
    first, _ = generate(data_rng(), **settings)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.random.random()  # advancing the global state must not matter
    second, _ = generate(data_rng(), **settings)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("num_features, num_classes", [(2, 2), (3, 3), (16, 5), (784, 10)])
def test_simplex_centres_are_exactly_separation_apart(num_features, num_classes):
    X, y = gaussian_blobs(
        data_rng(), num_samples=num_classes * 2, num_features=num_features,
        num_classes=num_classes, noise=0.0, separation=2.5, dtype="float64",
    )
    centres = X[::2]
    np.testing.assert_allclose(pairwise_distances(centres), 2.5, rtol=1e-12)
    np.testing.assert_allclose(centres.mean(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize("num_features, num_classes", [(1, 2), (1, 7), (2, 3), (2, 10), (4, 20)])
def test_grid_centres_are_at_least_separation_apart(num_features, num_classes):
    for data_seed in range(10):
        X, _ = gaussian_blobs(
            data_rng(data_seed), num_samples=num_classes, num_features=num_features,
            num_classes=num_classes, noise=0.0, separation=2.5, dtype="float64",
        )
        assert min(pairwise_distances(X)) >= 2.5 - 1e-12


def test_blob_noise_is_the_standard_deviation():
    X, y = gaussian_blobs(
        data_rng(), num_samples=20000, num_features=3, num_classes=2, noise=0.7, separation=4.0
    )
    for c in range(2):
        np.testing.assert_allclose(X[y == c].std(axis=0), 0.7, rtol=0.03)


def test_noiseless_spirals_lie_on_their_arms():
    X, y = spirals(data_rng(), num_samples=300, num_classes=3, noise=0.0, dtype="float64")
    radius = np.hypot(X[:, 0], X[:, 1])
    assert radius.min() >= SPIRAL_MIN_RADIUS - 1e-12 and radius.max() <= 1.0 + 1e-12
    angle = 2 * math.pi * (SPIRAL_TURNS * radius + y / 3)
    np.testing.assert_allclose(X[:, 0], radius * np.cos(angle), atol=1e-12)
    np.testing.assert_allclose(X[:, 1], radius * np.sin(angle), atol=1e-12)


@pytest.mark.parametrize(
    "generate, change, field",
    [
        (gaussian_blobs, {"num_classes": 1}, "num_classes"),
        (gaussian_blobs, {"num_samples": 2}, "num_samples"),
        (gaussian_blobs, {"num_samples": 100.0}, "num_samples"),
        (gaussian_blobs, {"num_features": 0}, "num_features"),
        (gaussian_blobs, {"num_features": True}, "num_features"),
        (gaussian_blobs, {"noise": -0.1}, "noise"),
        (gaussian_blobs, {"noise": math.nan}, "noise"),
        (gaussian_blobs, {"separation": 0.0}, "separation"),
        (gaussian_blobs, {"separation": None}, "separation"),
        (gaussian_blobs, {"separation": math.inf}, "separation"),
        (gaussian_blobs, {"dtype": "float16"}, "dtype"),
        (spirals, {"num_classes": 1}, "num_classes"),
        (spirals, {"noise": -1.0}, "noise"),
        (spirals, {"dtype": "int32"}, "dtype"),
    ],
)
def test_invalid_settings(generate, change, field):
    settings = BLOBS if generate is gaussian_blobs else SPIRALS
    with pytest.raises(DataError, match=field):
        generate(data_rng(), **{**settings, **change})


@pytest.mark.parametrize("rng", [None, 0, np.random.default_rng])
@pytest.mark.parametrize("generate, settings", GENERATORS)
def test_a_generator_object_is_required(generate, settings, rng):
    with pytest.raises(DataError, match="rng"):
        generate(rng, **settings)


@pytest.mark.parametrize(
    "change", [{"separation": 1e39}, {"noise": 1e39}, {"noise": 1e308, "dtype": "float64"}]
)
def test_overflow_is_an_error_not_infinity(change):
    with pytest.raises(DataError, match="not finite"):
        gaussian_blobs(data_rng(), **{**BLOBS, **change})
