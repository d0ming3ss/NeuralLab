import numpy as np
import pytest

from nnlab.numpy_nn.losses import cross_entropy, cross_entropy_grad


def test_uniform_logits_give_log_k():
    assert cross_entropy(np.zeros((4, 10)), np.array([0, 3, 7, 9])) == pytest.approx(np.log(10))


def test_known_value_is_batch_mean():
    logits = np.array([[0.0, np.log(3)], [0.0, 0.0]])
    expected = -(np.log(0.75) + np.log(0.5)) / 2
    assert cross_entropy(logits, np.array([1, 0])) == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_logits_stay_finite_and_exact(dtype):
    logits = np.array([[1000.0, 0.0]], dtype=dtype)
    assert cross_entropy(logits, np.array([0])) == 0.0
    # The true-class probability underflows to 0, but the loss must not be inf.
    assert cross_entropy(logits, np.array([1])) == pytest.approx(1000.0)
    np.testing.assert_array_equal(cross_entropy_grad(logits, np.array([1])), [[1, -1]])


def test_gradient_known_value():
    grad = cross_entropy_grad(np.array([[0.0, np.log(3)], [0.0, 0.0]]), np.array([1, 0]))
    np.testing.assert_allclose(grad, [[0.125, -0.125], [-0.25, 0.25]])


def test_gradient_does_not_modify_logits():
    logits = np.array([[1.0, 2.0, 3.0]])
    cross_entropy_grad(logits, np.array([0]))
    np.testing.assert_array_equal(logits, [[1, 2, 3]])


@pytest.mark.parametrize("function", [cross_entropy, cross_entropy_grad])
@pytest.mark.parametrize(
    "logits, labels, error",
    [
        (np.zeros(3), np.array([0]), ValueError),
        (np.zeros((0, 3)), np.array([], dtype=int), ValueError),
        (np.zeros((2, 3)), np.array([0]), ValueError),
        (np.zeros((2, 3)), np.array([[0], [1]]), ValueError),
        (np.zeros((2, 3)), np.array([0, 3]), ValueError),
        (np.zeros((2, 3)), np.array([-1, 0]), ValueError),
        (np.zeros((2, 3)), np.array([0.0, 1.0]), TypeError),
    ],
)
def test_invalid_inputs(function, logits, labels, error):
    with pytest.raises(error):
        function(logits, labels)
