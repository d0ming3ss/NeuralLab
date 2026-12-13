"""D1: `MLP.logits(x)` equals the forward-pass logits and leaves every cache alone."""

import copy

import numpy as np
import pytest

from nnlab.numpy_nn import losses
from nnlab.numpy_nn.model import MLP

SIZES = (5, 7, 4, 3)


def batch(n=6, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, SIZES[0])).astype(dtype), rng.integers(0, SIZES[-1], n)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_logits_equal_forward_bit_for_bit(dtype):
    model = MLP(SIZES, rng=1, dtype=dtype)
    x, _ = batch(dtype=dtype)
    logits = model.logits(x)
    forward = model.forward(x)
    assert logits.dtype == forward.dtype == dtype
    assert logits.shape == (6, 3)
    assert logits.tobytes() == forward.tobytes()


def test_logits_casts_inputs_like_forward():
    model = MLP(SIZES, rng=1, dtype=np.float32)
    x, _ = batch(dtype=np.float64)
    assert model.logits(x).tobytes() == model.forward(x).tobytes()


def test_logits_leaves_an_empty_cache_empty():
    model = MLP(SIZES, rng=1)
    model.logits(batch()[0])
    assert model._cache is None
    with pytest.raises(RuntimeError):
        model.backward(np.zeros((6, 3), np.float32))


def test_logits_between_forward_and_backward_changes_nothing():
    x, y = batch(seed=1)
    reference = MLP(SIZES, rng=2)
    model = MLP(SIZES, rng=2)
    model.grads = {"W1": np.ones((5, 7), np.float32)}  # stale grads must survive too

    logits = model.forward(x)
    cache = model._cache
    cache_copy = copy.deepcopy(cache)
    params_copy = copy.deepcopy(model.params)
    grads_copy = copy.deepcopy(model.grads)

    model.logits(batch(n=9, seed=2)[0])  # a different batch in between

    assert model._cache is cache
    for kept, saved in zip(cache[0] + cache[1], cache_copy[0] + cache_copy[1]):
        assert kept.tobytes() == saved.tobytes()
    for name in params_copy:
        assert model.params[name].tobytes() == params_copy[name].tobytes()
    assert model.grads.keys() == grads_copy.keys()
    assert model.grads["W1"].tobytes() == grads_copy["W1"].tobytes()

    # backward still differentiates the forward batch, not the logits batch.
    grads = model.backward(losses.cross_entropy_grad(logits, y))
    reference.loss_and_gradients(x, y)
    for name, grad in grads.items():
        assert grad.tobytes() == reference.grads[name].tobytes()


@pytest.mark.parametrize(
    "x, error",
    [
        (np.zeros((2, 4), np.float32), ValueError),
        (np.zeros((0, 5), np.float32), ValueError),
        (np.zeros((2, 5), np.int64), TypeError),
        (np.full((2, 5), np.nan, np.float32), ValueError),
        (np.full((2, 5), 1e39), ValueError),
    ],
)
def test_logits_validates_inputs_like_forward(x, error):
    model = MLP(SIZES, rng=1)
    with pytest.raises(error):
        model.logits(x)
    with pytest.raises(error):
        model.forward(x)
    assert model._cache is None
