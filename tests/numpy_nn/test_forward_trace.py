"""D18: `MLP.forward_trace(x)` and `MLP.from_params(params)`."""

import copy

import numpy as np
import pytest

from nnlab.numpy_nn import activations
from nnlab.numpy_nn.model import MLP

SIZES = (5, 7, 4, 3)


def batch(n=6, seed=0, dtype=np.float32):
    return np.random.default_rng(seed).standard_normal((n, SIZES[0])).astype(dtype)


# --- forward_trace ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trace_is_bit_identical_to_the_training_forward_pass(dtype):
    model = MLP(SIZES, rng=1, dtype=dtype)
    x = batch(dtype=dtype)
    trace = model.forward_trace(x)
    model.forward(x)
    cached_inputs, cached_pre = model._cache
    assert len(trace.inputs) == len(cached_inputs) == 3
    assert len(trace.pre_activations) == len(cached_pre) == 3
    for ours, theirs in zip(trace.inputs + trace.pre_activations, cached_inputs + cached_pre):
        assert ours.dtype == theirs.dtype == dtype
        assert ours.shape == theirs.shape
        assert ours.tobytes() == theirs.tobytes()
    assert trace.pre_activations[-1].tobytes() == model.logits(x).tobytes()


def test_trace_shapes_follow_the_layer_sizes():
    trace = MLP(SIZES, rng=1).forward_trace(batch(n=2))
    assert [a.shape for a in trace.inputs] == [(2, 5), (2, 7), (2, 4)]
    assert [z.shape for z in trace.pre_activations] == [(2, 7), (2, 4), (2, 3)]


def test_hidden_activations_are_relu_of_pre_activations():
    trace = MLP(SIZES, rng=3).forward_trace(batch())
    for a, z in zip(trace.inputs[1:], trace.pre_activations[:-1]):
        assert np.array_equal(a, activations.relu(z))


def test_trace_leaves_the_backward_cache_alone():
    model = MLP(SIZES, rng=1)
    model.forward_trace(batch())
    assert model._cache is None
    first = batch(seed=1)
    model.forward(first)
    cache = copy.deepcopy(model._cache)
    model.forward_trace(batch(seed=2))
    for before, after in zip(cache[0] + cache[1], model._cache[0] + model._cache[1]):
        assert before.tobytes() == after.tobytes()


def test_trace_does_not_change_parameters():
    model = MLP(SIZES, rng=1)
    before = {k: v.copy() for k, v in model.params.items()}
    model.forward_trace(batch())
    assert all(np.array_equal(before[k], v) for k, v in model.params.items())


def test_trace_validates_input_like_forward():
    model = MLP(SIZES, rng=1)
    with pytest.raises(TypeError):
        model.forward_trace(np.ones((2, 5), dtype=np.int64))
    with pytest.raises(ValueError):
        model.forward_trace(np.full((2, 5), np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        model.forward_trace(np.ones((2, 4), dtype=np.float32))


# --- from_params ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_from_params_reproduces_the_model_exactly(dtype):
    source = MLP(SIZES, rng=5, dtype=dtype)
    rebuilt = MLP.from_params(source.params, dtype=dtype)
    assert rebuilt.layer_sizes == SIZES
    assert rebuilt.num_layers == 3
    assert rebuilt.dtype == dtype
    x = batch(dtype=dtype)
    assert rebuilt.logits(x).tobytes() == source.logits(x).tobytes()
    for name, value in source.params.items():
        assert rebuilt.params[name].tobytes() == value.tobytes()


def test_from_params_copies_and_draws_no_random_numbers():
    source = MLP(SIZES, rng=5)
    state = np.random.get_state()
    rebuilt = MLP.from_params(source.params)
    assert np.random.get_state()[1].tobytes() == state[1].tobytes()
    rebuilt.params["W1"][0, 0] += 1
    assert rebuilt.params["W1"][0, 0] != source.params["W1"][0, 0]
    assert all(not np.shares_memory(rebuilt.params[k], source.params[k]) for k in source.params)


def test_from_params_model_trains_like_the_source():
    source = MLP(SIZES, rng=5)
    rebuilt = MLP.from_params(source.params)
    x, y = batch(), np.array([0, 1, 2, 0, 1, 2])
    assert rebuilt.loss_and_gradients(x, y) == source.loss_and_gradients(x, y)
    for name in source.grads:
        assert rebuilt.grads[name].tobytes() == source.grads[name].tobytes()


def params_of(**overrides):
    params = dict(MLP(SIZES, rng=0).params)
    params.update(overrides)
    return {k: v for k, v in params.items() if v is not None}


@pytest.mark.parametrize("params, error", [
    (params_of(W3=None), ValueError),                                   # missing key
    (params_of(b3=None, W3=None, W4=np.ones((3, 2), np.float32)), ValueError),  # gap
    (params_of(extra=np.ones(2, np.float32)), ValueError),              # unknown key
    (params_of(W2=np.ones((6, 4), np.float32)), ValueError),            # broken chain
    (params_of(b2=np.ones(5, np.float32)), ValueError),                 # bias shape
    (params_of(b1=np.ones((7, 1), np.float32)), ValueError),            # bias ndim
    (params_of(W1=np.ones((5, 7), np.float64)), TypeError),             # dtype mismatch
    (params_of(W1=np.ones((5, 7), np.int32)), TypeError),
    (params_of(W2=np.full((7, 4), np.inf, np.float32)), ValueError),    # non-finite
    (params_of(W1=[[1.0] * 7] * 5), ValueError),                        # not an array
    ({}, ValueError),
])
def test_from_params_rejects_invalid_parameters(params, error):
    with pytest.raises(error):
        MLP.from_params(params)


def test_from_params_rejects_other_dtypes_and_non_mappings():
    with pytest.raises(ValueError):
        MLP.from_params(MLP(SIZES, rng=0).params, dtype=np.float16)
    with pytest.raises(TypeError):
        MLP.from_params([("W1", np.ones((2, 2), np.float32))])
