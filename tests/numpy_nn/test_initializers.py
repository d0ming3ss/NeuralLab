import numpy as np
import pytest

from nnlab.numpy_nn.initializers import he_normal
from nnlab.numpy_nn.model import MLP


def test_he_normal_statistics():
    weights = he_normal(784, 512, np.random.default_rng(0), np.float64)
    expected_std = np.sqrt(2 / 784)
    assert weights.shape == (784, 512)
    assert weights.std() == pytest.approx(expected_std, rel=0.01)
    assert abs(weights.mean()) < 0.01 * expected_std


def test_biases_start_at_zero():
    model = MLP(rng=0)
    for name in ("b1", "b2", "b3"):
        assert not model.params[name].any()


def test_same_seed_gives_identical_parameters():
    first, second = MLP(rng=123), MLP(rng=123)
    from_generator = MLP(rng=np.random.default_rng(123))
    for name, value in first.params.items():
        np.testing.assert_array_equal(value, second.params[name])
        np.testing.assert_array_equal(value, from_generator.params[name])


def test_different_seed_gives_different_weights():
    assert not np.array_equal(MLP(rng=1).params["W1"], MLP(rng=2).params["W1"])


def test_global_numpy_seed_is_irrelevant():
    np.random.seed(1)
    first = MLP(rng=5)
    np.random.seed(2)
    np.testing.assert_array_equal(first.params["W1"], MLP(rng=5).params["W1"])


def test_float32_and_float64_share_values():
    low, high = MLP(rng=0), MLP(rng=0, dtype=np.float64)
    np.testing.assert_array_equal(low.params["W1"], high.params["W1"].astype(np.float32))


def test_unseeded_initialization_is_rejected():
    with pytest.raises(TypeError):
        MLP(rng=None)
