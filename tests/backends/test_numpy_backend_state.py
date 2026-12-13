"""NumPy backend state_dict / load_state_dict: round trip, validation, atomicity, aliasing."""

import numpy as np
import pytest
from backend_helpers import OPTIMIZERS, assert_same, make_backend, make_batch, snapshot

from nnlab.backends.numpy_backend import _thaw
from nnlab.training.backend import BackendState, BackendStateError, BackendUsageError
from nnlab.training.errors import NonFiniteError


def trained(optimizer="adam", steps=3, seed=0):
    backend = make_backend(optimizer, seed=seed)
    for step in range(steps):
        backend.train_step(*make_batch(seed=200 + step))
    return backend


def modified(state, arrays=None, drop=(), meta=None):
    """A new BackendState with some arrays replaced or dropped, or with other meta."""
    new_arrays = {k: v for k, v in state.arrays.items() if k not in drop}
    new_arrays.update(arrays or {})
    return BackendState(arrays=new_arrays, meta=_thaw(state.meta) if meta is None else meta)


def with_meta(state, change):
    meta = _thaw(state.meta)
    change(meta)
    return modified(state, meta=meta)


# --- round trip -----------------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_state_holds_model_and_optimizer_state(optimizer):
    state = trained(optimizer).state_dict()
    params = {"W1", "b1", "W2", "b2", "W3", "b3"}
    expected = {f"model.{p}" for p in params}
    if optimizer == "adam":
        expected |= {f"optimizer.{s}.{p}" for s in ("m", "v") for p in params}
        assert state.meta["optimizer"]["t"] == 3
    assert set(state.arrays) == expected
    assert state.meta["backend"] == "numpy"
    assert state.meta["layer_sizes"] == (4, 8, 6, 3)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_round_trip_restores_state_and_resumes_identically(optimizer):
    source = trained(optimizer)
    target = make_backend(optimizer, seed=99)  # different initial parameters
    target.load_state_dict(source.state_dict())
    assert_same(snapshot(target)["params"], snapshot(source)["params"])
    assert_same(snapshot(target)["optimizer"], snapshot(source)["optimizer"])
    for step in range(4):
        batch = make_batch(seed=300 + step)
        assert source.train_step(*batch) == target.train_step(*batch)
    assert_same(snapshot(target)["params"], snapshot(source)["params"])
    assert_same(snapshot(target)["optimizer"], snapshot(source)["optimizer"])


def test_loading_an_untrained_adam_state_resets_the_moments():
    fresh = make_backend("adam", seed=5)
    initial = fresh.state_dict()
    assert initial.meta["optimizer"]["t"] == 0
    assert set(initial.arrays) == {k for k in initial.arrays if k.startswith("model.")}

    backend = trained("adam")
    backend.load_state_dict(initial)
    assert backend._optimizer.t == 0
    assert backend._optimizer.m == {} and backend._optimizer.v == {}
    batch = make_batch(seed=1)
    assert backend.train_step(*batch) == fresh.train_step(*batch)
    assert_same(snapshot(backend)["optimizer"], snapshot(fresh)["optimizer"])


# --- aliasing -------------------------------------------------------------


def test_state_dict_returns_read_only_copies():
    backend = trained()
    state = backend.state_dict()
    live = {**{f"model.{k}": v for k, v in backend._model.params.items()},
            **backend._optimizer_arrays()}
    for name, array in state.arrays.items():
        assert not np.shares_memory(array, live[name]), name
        assert not array.flags.writeable, name
    frozen = {k: v.copy() for k, v in state.arrays.items()}
    backend.train_step(*make_batch(seed=7))
    for name, array in state.arrays.items():
        assert np.array_equal(array, frozen[name]), "training changed an earlier snapshot"


def test_loaded_arrays_do_not_alias_caller_arrays():
    source = trained().state_dict()
    caller_arrays = {k: np.array(v) for k, v in source.arrays.items()}  # writeable, caller-owned
    state = BackendState(arrays=caller_arrays, meta=_thaw(source.meta))
    backend = make_backend("adam", seed=8)
    backend.load_state_dict(state)
    loaded = {**{f"model.{k}": v for k, v in backend._model.params.items()},
              **backend._optimizer_arrays()}
    assert set(loaded) == set(caller_arrays)
    expected = {k: v.copy() for k, v in caller_arrays.items()}
    for name, array in loaded.items():
        assert not np.shares_memory(array, caller_arrays[name])
        assert not np.shares_memory(array, state.arrays[name])
        assert array.flags.writeable and array.flags.owndata
        caller_arrays[name][...] = 123.0  # the caller scribbles on its own arrays
    for name, array in loaded.items():
        assert np.array_equal(array, expected[name]), name


# --- invalid states are rejected atomically -------------------------------


def _drop(name):
    return lambda s: modified(s, drop=(name,))


def _replace(name, fn):
    return lambda s: modified(s, arrays={name: fn(np.array(s.arrays[name]))})


def _set_nan(a):
    a.flat[-1] = np.nan
    return a


def _set_inf(a):
    a.flat[0] = np.inf
    return a


def _negate(a):
    a.flat[-1] = -1.0
    return a


def _set_optimizer(key, value):
    def change(meta):
        meta["optimizer"][key] = value
    return lambda s: with_meta(s, change)


def _set_meta(key, value):
    def change(meta):
        meta[key] = value
    return lambda s: with_meta(s, change)


INVALID = {
    "missing parameter": (_drop("model.b2"), BackendStateError),
    "missing last moment": (_drop("optimizer.v.b3"), BackendStateError),
    "unknown array": (lambda s: modified(s, arrays={"model.W9": np.zeros(1, np.float32)}),
                      BackendStateError),
    "wrong shape": (_replace("model.W2", lambda a: a.T.copy()), BackendStateError),
    "wrong dtype": (_replace("model.W1", lambda a: a.astype(np.float64)), BackendStateError),
    "NaN parameter": (_replace("model.b3", _set_nan), NonFiniteError),
    "inf first moment": (_replace("optimizer.m.W3", _set_inf), NonFiniteError),
    "NaN last second moment": (_replace("optimizer.v.b3", _set_nan), NonFiniteError),
    "negative second moment": (_replace("optimizer.v.b3", _negate), BackendStateError),
    "other backend": (_set_meta("backend", "torch"), BackendStateError),
    "other format": (_set_meta("format", 2), BackendStateError),
    "other layer sizes": (_set_meta("layer_sizes", [4, 8, 6, 2]), BackendStateError),
    "other dtype": (_set_meta("dtype", "float64"), BackendStateError),
    "unknown meta key": (_set_meta("extra", 1), BackendStateError),
    "other optimizer": (_set_optimizer("name", "sgd"), BackendStateError),
    "other learning rate": (_set_optimizer("learning_rate", 0.5), BackendStateError),
    "other beta1": (_set_optimizer("beta1", 0.8), BackendStateError),
    "negative timestep": (_set_optimizer("t", -1), BackendStateError),
    "bool timestep": (_set_optimizer("t", True), BackendStateError),
    "float timestep": (_set_optimizer("t", 3.0), BackendStateError),
    "missing timestep": (lambda s: with_meta(s, lambda m: m["optimizer"].pop("t")),
                         BackendStateError),
    "t > 0 without moments": (
        lambda s: modified(s, drop=[k for k in s.arrays if k.startswith("optimizer.")]),
        BackendStateError),
    "t = 0 with moments": (_set_optimizer("t", 0), BackendStateError),
    "no optimizer meta": (lambda s: with_meta(s, lambda m: m.pop("optimizer")),
                          BackendStateError),
}


@pytest.mark.parametrize("case", sorted(INVALID))
def test_invalid_state_is_rejected_and_changes_nothing(case):
    make_invalid, error = INVALID[case]
    backend = trained("adam")
    invalid = make_invalid(trained("adam", steps=5, seed=1).state_dict())
    before = snapshot(backend)
    with pytest.raises(error):
        backend.load_state_dict(invalid)
    assert_same(snapshot(backend), before)


def test_sgd_state_rejects_adam_state_and_vice_versa():
    for target, source in (("sgd", "adam"), ("adam", "sgd")):
        backend = trained(target)
        before = snapshot(backend)
        with pytest.raises(BackendStateError):
            backend.load_state_dict(trained(source).state_dict())
        assert_same(snapshot(backend), before)


@pytest.mark.parametrize("value", [None, {"model.W1": np.zeros((4, 8), np.float32)}])
def test_non_state_objects_are_rejected(value):
    backend = trained()
    before = snapshot(backend)
    with pytest.raises(BackendStateError):
        backend.load_state_dict(value)
    assert_same(snapshot(backend), before)


def test_load_is_refused_inside_eval_mode():
    backend = trained()
    with backend.eval_mode():
        with pytest.raises(BackendUsageError):
            backend.load_state_dict(backend.state_dict())
