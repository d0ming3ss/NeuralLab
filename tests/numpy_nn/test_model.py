import numpy as np
import pytest

from nnlab.numpy_nn.losses import cross_entropy_grad
from nnlab.numpy_nn.model import MLP


def hand_network() -> MLP:
    """A 2-2-2-2 network with integer weights, small enough to compute by hand."""
    model = MLP((2, 2, 2, 2), rng=0, dtype=np.float64)
    values = {
        "W1": [[1, -1], [0.5, 1]], "b1": [0, -2],
        "W2": [[1, 2], [3, 4]], "b2": [-3, 1],
        "W3": [[1, 1], [2, -1]], "b3": [0.5, 0],
    }
    for name, value in values.items():
        model.params[name][...] = value
    return model


def test_hand_computed_forward():
    # Z1 = [2, -1]  A1 = [2, 0]
    # Z2 = [-1, 5]  A2 = [0, 5]
    # Z3 = [10.5, -5]
    np.testing.assert_array_equal(hand_network().forward(np.array([[1.0, 2.0]])), [[10.5, -5]])


def test_hand_computed_backward():
    model = hand_network()
    model.loss_and_gradients(np.array([[1.0, 2.0]]), np.array([1]))
    p = 1 / (1 + np.exp(-15.5))  # probability of the wrong class, 0
    expected = {
        "W3": [[0, 0], [5 * p, -5 * p]], "b3": [p, -p],
        "W2": [[0, 6 * p], [0, 0]], "b2": [0, 3 * p],
        "W1": [[6 * p, 0], [12 * p, 0]], "b1": [6 * p, 0],
    }
    for name, value in expected.items():
        np.testing.assert_allclose(model.grads[name], value, rtol=1e-12, atol=1e-15, err_msg=name)


@pytest.mark.parametrize("batch", [1, 7, 128])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shapes_and_dtypes(batch, dtype):
    model = MLP(rng=0, dtype=dtype)
    x = np.random.default_rng(1).random((batch, 784), dtype=np.float32)
    y = np.arange(batch) % 10

    assert [model.params[n].shape for n in ("W1", "b1", "W2", "b2", "W3", "b3")] == [
        (784, 128), (128,), (128, 64), (64,), (64, 10), (10,),
    ]
    assert sum(p.size for p in model.params.values()) == 109_386

    logits = model.forward(x)
    assert logits.shape == (batch, 10) and logits.dtype == dtype
    model.backward(cross_entropy_grad(logits, y))
    assert model.grads.keys() == model.params.keys()
    for name, grad in model.grads.items():
        assert grad.shape == model.params[name].shape and grad.dtype == dtype


def test_probabilities_and_predictions_are_valid():
    model = MLP(rng=0)
    x = np.random.default_rng(1).random((32, 784), dtype=np.float32)
    probs, classes = model.predict_proba(x), model.predict(x)
    assert probs.shape == (32, 10) and classes.shape == (32,)
    assert np.all(probs >= 0)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(classes, probs.argmax(axis=1))


def test_single_and_batch_predictions_agree():
    model = MLP(rng=0, dtype=np.float64)
    x = np.random.default_rng(1).random((5, 784))
    batched = model.predict_proba(x)
    for i in range(5):
        np.testing.assert_allclose(model.predict_proba(x[i : i + 1])[0], batched[i], rtol=1e-12)


def test_prediction_does_not_disturb_pending_backward():
    x = np.array([[1.0, 2.0]])
    y = np.array([1])
    reference = hand_network()
    reference.loss_and_gradients(x, y)

    model = hand_network()
    logits = model.forward(x)
    model.predict_proba(np.array([[-3.0, 4.0]]))
    model.backward(cross_entropy_grad(logits, y))
    for name, grad in reference.grads.items():
        np.testing.assert_array_equal(model.grads[name], grad)


@pytest.mark.parametrize(
    "x, error",
    [
        (np.zeros(784), ValueError),
        (np.zeros((1, 783)), ValueError),
        (np.zeros((1, 28, 28)), ValueError),
        (np.zeros((0, 784)), ValueError),
        (np.zeros((1, 784), dtype=np.uint8), TypeError),
    ],
)
@pytest.mark.parametrize("method", ["forward", "predict", "predict_proba"])
def test_invalid_input(method, x, error):
    with pytest.raises(error):
        getattr(MLP(rng=0), method)(x)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["forward", "predict", "predict_proba"])
def test_non_finite_input_is_rejected(method, dtype, value):
    x = np.zeros((3, 784), dtype=dtype)
    x[1, 5] = value  # one bad pixel in one sample of a batch
    with pytest.raises(ValueError, match="input contains NaN or infinity"):
        getattr(MLP(rng=0), method)(x)


@pytest.mark.parametrize("value", [1e39, -1e39], ids=["+overflow", "-overflow"])
@pytest.mark.parametrize("method", ["forward", "predict", "predict_proba"])
def test_input_overflowing_model_dtype_is_rejected(method, value):
    x = np.zeros((3, 784), dtype=np.float64)
    x[1, 5] = value  # finite in float64, infinite once cast to float32
    assert np.isfinite(x).all()
    with pytest.raises(ValueError, match="input contains NaN or infinity"):
        getattr(MLP(rng=0, dtype=np.float32), method)(x)


@pytest.mark.parametrize("input_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["forward", "predict", "predict_proba"])
def test_finite_input_is_accepted(method, input_dtype):
    x = np.random.default_rng(1).random((3, 784)).astype(input_dtype)
    output = getattr(MLP(rng=0, dtype=np.float32), method)(x)
    assert len(output) == 3 and np.isfinite(output).all()


def test_backward_requires_a_fresh_forward():
    model = hand_network()
    dlogits = np.zeros((1, 2))
    with pytest.raises(RuntimeError):
        model.backward(dlogits)
    model.forward(np.array([[1.0, 2.0]]))
    model.backward(dlogits)
    with pytest.raises(RuntimeError):
        model.backward(dlogits)


def test_backward_rejects_wrong_shape():
    model = hand_network()
    model.forward(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        model.backward(np.zeros((1, 3)))


@pytest.mark.parametrize("sizes", [(784,), (784, 0, 10), ()])
def test_invalid_layer_sizes(sizes):
    with pytest.raises(ValueError):
        MLP(sizes, rng=0)


def test_invalid_dtype():
    with pytest.raises(ValueError):
        MLP(rng=0, dtype=np.int32)
