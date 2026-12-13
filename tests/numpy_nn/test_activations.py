import numpy as np
import pytest

from nnlab.numpy_nn.activations import log_softmax, relu, relu_derivative, softmax


def test_relu():
    z = np.array([[-2.0, -0.0, 0.0, 1e-12, 3.0]])
    np.testing.assert_array_equal(relu(z), [[0, 0, 0, 1e-12, 3]])


def test_relu_derivative_is_zero_at_zero():
    z = np.array([-2.0, -0.0, 0.0, 1e-12, 3.0])
    np.testing.assert_array_equal(relu_derivative(z), [0, 0, 0, 1, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_activations_preserve_dtype(dtype):
    z = np.array([[-1.0, 2.0]], dtype=dtype)
    for function in (relu, relu_derivative, softmax, log_softmax):
        assert function(z).dtype == dtype


def test_softmax_known_value():
    np.testing.assert_allclose(softmax(np.array([[0.0, np.log(3)]])), [[0.25, 0.75]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_softmax_is_stable_for_extreme_logits(dtype):
    z = np.array([[1e4, 0, -1e4], [-1e4, -1e4, -1e4], [1e4, 1e4, 1e4]], dtype=dtype)
    probs = softmax(z)
    np.testing.assert_allclose(probs, [[1, 0, 0], [1 / 3] * 3, [1 / 3] * 3], rtol=1e-6)
    assert np.all(np.isfinite(log_softmax(z)))


def test_softmax_rows_sum_to_one():
    z = np.random.default_rng(0).normal(scale=50, size=(100, 10))
    probs = softmax(z)
    assert np.all((probs >= 0) & (probs <= 1))
    np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.exp(log_softmax(z)), probs, atol=1e-12)
