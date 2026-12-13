"""NumPy backend training step: correctness, non-finite handling, determinism."""

import numpy as np
import pytest
from backend_helpers import OPTIMIZERS, assert_same, make_backend, make_batch, snapshot

from nnlab.numpy_nn.model import MLP
from nnlab.numpy_nn.optimizers import SGD, Adam
from nnlab.training.backend import BackendState, BackendUsageError, BatchError, StepResult
from nnlab.training.errors import NonFiniteError
from nnlab.training.seeding import generator

F32 = np.float32
TINY = (2, 3, 2)


def reference(optimizer: str, learning_rate: float, layer_sizes, dtype="float32", seed=0):
    """The Phase 1A model and optimizer, driven by hand."""
    model = MLP(layer_sizes, rng=generator(seed, "init"), dtype=dtype)
    opt = SGD(learning_rate) if optimizer == "sgd" else Adam(learning_rate)
    return model, opt


def install(backend, **params):
    """Replace parameters through the public state interface."""
    state = backend.state_dict()
    arrays = dict(state.arrays)
    for name, value in params.items():
        key = f"model.{name}"
        arrays[key] = np.broadcast_to(np.asarray(value, arrays[key].dtype), arrays[key].shape)
    backend.load_state_dict(BackendState(arrays=arrays, meta=state.meta))


class StepSpy:
    """Wraps optimizer.step and counts calls."""

    def __init__(self, step):
        self.step, self.calls = step, 0

    def __call__(self, params, grads):
        self.calls += 1
        return self.step(params, grads)


def spy_on_step(backend, monkeypatch) -> StepSpy:
    spy = StepSpy(backend._optimizer.step)
    monkeypatch.setattr(backend._optimizer, "step", spy)
    return spy


# --- correctness ----------------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_step_matches_the_reference_model_bit_for_bit(optimizer, dtype):
    lr = 0.05
    backend = make_backend(optimizer, learning_rate=lr, dtype=dtype)
    model, opt = reference(optimizer, lr, backend._model.layer_sizes, dtype)
    for step in range(5):
        x, y = make_batch(n=12, seed=10 + step, dtype=np.dtype(dtype))
        expected_logits = model.logits(x)
        expected_loss = model.loss_and_gradients(x, y)
        opt.step(model.params, model.grads)

        result = backend.train_step(x, y)
        assert isinstance(result, StepResult)
        assert result.loss == expected_loss
        assert result.correct == int(np.sum(np.argmax(expected_logits, axis=1) == y))
        assert result.size == 12
        assert_same(backend._model.params, model.params)
        if optimizer == "adam":
            assert backend._optimizer.t == opt.t == step + 1
            assert_same(backend._optimizer.m, opt.m)
            assert_same(backend._optimizer.v, opt.v)


def test_loss_is_the_batch_mean_of_per_sample_cross_entropy():
    backend = make_backend("sgd")
    x, y = make_batch(n=10)
    params = {k: v.astype(np.float64) for k, v in backend._model.params.items()}
    a = np.maximum(x @ params["W1"] + params["b1"], 0)
    a = np.maximum(a @ params["W2"] + params["b2"], 0)
    z = a @ params["W3"] + params["b3"]
    z = z - z.max(axis=1, keepdims=True)
    per_sample = -(z[np.arange(10), y] - np.log(np.exp(z).sum(axis=1)))
    result = backend.train_step(x, y)
    # Weighting the mean by size recovers the sum, so batches combine exactly.
    assert result.loss * result.size == pytest.approx(per_sample.sum(), rel=1e-5)
    assert result.correct == int(np.sum(np.argmax(z, axis=1) == y))


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_valid_step_updates_every_parameter(optimizer):
    backend = make_backend(optimizer)
    before = snapshot(backend)["params"]
    backend.train_step(*make_batch())
    for name, value in backend._model.params.items():
        assert np.all(np.isfinite(value))
        assert not np.array_equal(value, before[name]), name
    assert backend._failure is None


def test_learning_rate_is_exposed():
    assert make_backend("adam", learning_rate=0.003).learning_rate == 0.003
    assert make_backend("sgd", learning_rate=0.2).learning_rate == 0.2


# --- batch validation -----------------------------------------------------


@pytest.mark.parametrize(
    "x, y",
    [
        ([[0.0] * 4], np.array([0])),                               # x not an array
        (np.zeros((2, 4), np.int64), np.array([0, 1])),             # integer x (raw pixels)
        (np.zeros((2, 5), F32), np.array([0, 1])),                  # wrong feature count
        (np.zeros((0, 4), F32), np.zeros(0, np.int64)),             # empty batch
        (np.zeros(4, F32), np.array([0])),                          # 1-D x
        (np.zeros((2, 4), F32), [0, 1]),                            # y not an array
        (np.zeros((2, 4), F32), np.array([0.0, 1.0])),              # float labels
        (np.zeros((2, 4), F32), np.array([True, False])),           # bool labels
        (np.zeros((2, 4), F32), np.array([0, 1, 2])),               # length mismatch
        (np.zeros((2, 4), F32), np.array([0, 3])),                  # label too large
        (np.zeros((2, 4), F32), np.array([-1, 0])),                 # negative label
        (np.full((2, 4), np.nan, F32), np.array([0, 1])),           # NaN input
        (np.full((2, 4), 1e39), np.array([0, 1])),                  # overflows float32
    ],
)
def test_invalid_batches_are_rejected_without_changes(x, y):
    backend = make_backend("adam")
    before = snapshot(backend)
    with pytest.raises(BatchError):
        backend.train_step(x, y)
    assert_same(snapshot(backend), before)


# --- non-finite values ----------------------------------------------------


def test_non_finite_logits_fail_before_any_update(monkeypatch):
    backend = make_backend("adam", layer_sizes=TINY)
    install(backend, W1=1e30)
    spy = spy_on_step(backend, monkeypatch)
    before = snapshot(backend)
    with pytest.raises(NonFiniteError, match="training logits"):
        backend.train_step(np.full((1, 2), 1e10, F32), np.array([0]))
    assert spy.calls == 0
    assert_same(snapshot(backend)["params"], before["params"])
    assert_same(snapshot(backend)["optimizer"], before["optimizer"])


def test_infinite_loss_from_finite_logits_fails_before_any_update(monkeypatch):
    backend = make_backend("adam", layer_sizes=TINY)
    install(backend, W2=0.0, b2=[3e38, -3e38])
    x, y = np.ones((1, 2), F32), np.array([1])
    with backend.eval_mode():
        assert np.all(np.isfinite(backend._model.logits(x)))  # precondition
    spy = spy_on_step(backend, monkeypatch)
    before = snapshot(backend)
    with pytest.raises(NonFiniteError, match="training loss"):
        backend.train_step(x, y)
    assert spy.calls == 0
    assert_same(snapshot(backend)["params"], before["params"])
    assert_same(snapshot(backend)["optimizer"], before["optimizer"])


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_overflowing_gradient_never_reaches_the_optimizer(optimizer, monkeypatch):
    # Huge inputs times tiny weights give finite logits and loss, but the
    # first-layer gradient x.T @ delta overflows float32.
    backend = make_backend(optimizer, layer_sizes=TINY)
    backend.train_step(*make_batch(layer_sizes=TINY))  # Adam: non-trivial m, v and t to protect
    install(backend, W1=1e-37, b1=0.0, W2=[[100.0, -100.0]] * 3, b2=0.0)  # keeps m, v, t
    spy = spy_on_step(backend, monkeypatch)
    before = snapshot(backend)
    with pytest.raises(NonFiniteError, match="gradient: W1"):
        backend.train_step(np.full((1, 2), 1e38, F32), np.array([1]))
    assert spy.calls == 0
    assert_same(snapshot(backend)["params"], before["params"])
    assert_same(snapshot(backend)["optimizer"], before["optimizer"])
    assert backend._failure is None  # nothing was damaged, so training may continue
    backend.train_step(*make_batch(seed=5, layer_sizes=TINY))
    assert spy.calls == 1


def test_nan_gradient_never_reaches_the_optimizer(monkeypatch):
    backend = make_backend("adam")
    backward = backend._model.backward

    def poisoned_backward(dlogits):
        grads = backward(dlogits)
        grads["b2"][0] = np.nan
        return grads

    monkeypatch.setattr(backend._model, "backward", poisoned_backward)
    spy = spy_on_step(backend, monkeypatch)
    before = snapshot(backend)
    with pytest.raises(NonFiniteError, match="gradient: b2"):
        backend.train_step(*make_batch())
    assert spy.calls == 0
    assert_same(snapshot(backend)["params"], before["params"])
    assert_same(snapshot(backend)["optimizer"], before["optimizer"])


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_non_finite_parameters_after_the_update_are_detected(optimizer):
    # A finite but absurd learning rate overflows the float32 parameters.
    backend = make_backend(optimizer, learning_rate=1e39)
    with pytest.raises(NonFiniteError, match="non-finite parameter"):
        backend.train_step(*make_batch())


def test_adam_second_moment_overflow_is_detected_even_with_finite_parameters():
    # Correction B: g**2 overflows Adam's v, while the update m / sqrt(v) is 0,
    # so every parameter stays finite. Only the optimizer-state check sees it.
    backend = make_backend("adam", layer_sizes=TINY)
    install(backend, W1=1e-29, b1=0.0)
    with pytest.raises(NonFiniteError, match=r"optimizer state: optimizer\.v\.W1"):
        backend.train_step(np.full((1, 2), 1e29, F32), np.array([1]))
    assert all(np.all(np.isfinite(p)) for p in backend._model.params.values())
    assert not np.all(np.isfinite(backend._optimizer.v["W1"]))


def test_corrupted_first_moment_is_detected(monkeypatch):
    backend = make_backend("adam")
    step = backend._optimizer.step

    def corrupting_step(params, grads):
        step(params, grads)
        backend._optimizer.m["W2"][0, 0] = np.inf

    monkeypatch.setattr(backend._optimizer, "step", corrupting_step)
    with pytest.raises(NonFiniteError, match=r"optimizer\.m\.W2"):
        backend.train_step(*make_batch())


def test_every_optimizer_state_array_is_checked():
    """Guards against a future optimizer state array that the backend would not inspect."""
    for optimizer in OPTIMIZERS:
        backend = make_backend(optimizer)
        backend.train_step(*make_batch())
        held = {
            f"optimizer.{attr}.{k}"
            for attr, value in vars(backend._optimizer).items()
            if isinstance(value, dict)
            for k, array in value.items()
            if isinstance(array, np.ndarray)
        }
        held |= {f"optimizer.{a}" for a, v in vars(backend._optimizer).items()
                 if isinstance(v, np.ndarray)}
        assert held == set(backend._optimizer_arrays())
        expected = 0 if optimizer == "sgd" else 2 * len(backend._model.params)
        assert len(held) == expected


@pytest.mark.parametrize("make_failure", ["non_finite", "interrupt"])
def test_failed_update_blocks_training_evaluation_and_state_until_reloaded(
    make_failure, monkeypatch
):
    backend = make_backend("adam")
    good = backend.state_dict()
    if make_failure == "non_finite":
        monkeypatch.setattr(backend._optimizer, "learning_rate", 1e39)
        with pytest.raises(NonFiniteError):
            backend.train_step(*make_batch())
    else:
        def interrupted(params, grads):
            params["W1"] -= 1.0  # partly applied, then interrupted
            raise KeyboardInterrupt

        monkeypatch.setattr(backend._optimizer, "step", interrupted)
        with pytest.raises(KeyboardInterrupt):
            backend.train_step(*make_batch())
    monkeypatch.undo()

    with pytest.raises(BackendUsageError):
        backend.train_step(*make_batch())
    with pytest.raises(BackendUsageError):
        backend.state_dict()  # the corrupted state can never be checkpointed
    with pytest.raises(BackendUsageError):
        with backend.eval_mode():
            pass
    assert not backend._in_eval

    backend.load_state_dict(good)
    backend.train_step(*make_batch())


# --- determinism ----------------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_equivalent_backends_train_identically(optimizer):
    a, b = make_backend(optimizer, seed=7), make_backend(optimizer, seed=7)
    for step in range(6):
        batch = make_batch(n=9, seed=step)
        assert a.train_step(*batch) == b.train_step(*batch)
    assert_same(snapshot(a), snapshot(b))


def test_different_init_seeds_differ():
    a, b = make_backend("sgd", seed=1), make_backend("sgd", seed=2)
    assert not np.array_equal(a._model.params["W1"], b._model.params["W1"])


def test_read_only_input_batches_are_accepted():
    x, y = make_batch()
    x.flags.writeable = False
    y.flags.writeable = False
    make_backend("adam").train_step(x, y)
