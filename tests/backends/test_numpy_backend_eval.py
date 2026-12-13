"""NumPy backend evaluation: results, isolation, the read-only guard and mode rules."""

import numpy as np
import pytest
from backend_helpers import OPTIMIZERS, assert_same, make_backend, make_batch, snapshot

from nnlab.numpy_nn import losses
from nnlab.training.backend import BackendUsageError, EvalResult
from nnlab.training.errors import NonFiniteError


def trained(optimizer="adam", steps=3):
    backend = make_backend(optimizer)
    for step in range(steps):
        backend.train_step(*make_batch(seed=100 + step))
    return backend


def protected_arrays(backend):
    return [*backend._model.params.values(), *backend._optimizer_arrays().values()]


# --- results --------------------------------------------------------------


def test_eval_batch_returns_loss_sum_and_correct_count():
    backend = trained()
    x, y = make_batch(n=11, seed=5)
    logits = backend._model.logits(x)
    with backend.eval_mode():
        result = backend.eval_batch(x, y)
    assert isinstance(result, EvalResult)
    assert result.loss_sum == losses.cross_entropy(logits, y) * 11
    assert result.correct == int(np.sum(np.argmax(logits, axis=1) == y))
    assert result.size == 11


def test_eval_and_train_agree_on_the_same_parameters():
    backend = trained()
    batch = make_batch(n=8, seed=6)
    with backend.eval_mode():
        evaluated = backend.eval_batch(*batch)
    stepped = backend.train_step(*batch)  # measured before its own update
    assert evaluated.loss_sum == stepped.loss * stepped.size
    assert evaluated.correct == stepped.correct


# --- isolation ------------------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_evaluation_changes_no_parameters_optimizer_state_grads_or_cache(optimizer):
    backend = trained(optimizer)
    # Leave a live forward cache, as if a training step were in progress.
    backend._model.forward(make_batch(n=4, seed=9)[0])
    cache = backend._model._cache
    before = snapshot(backend)
    if optimizer == "adam":
        assert before["optimizer"]["t"] == 3 and before["optimizer"]["m"]
    global_rng = np.random.get_state()

    with backend.eval_mode():
        for seed in range(5):
            backend.eval_batch(*make_batch(n=7, seed=seed))
        backend.state_dict()  # reading state is allowed while evaluating

    assert_same(snapshot(backend), before)
    assert backend._model._cache is cache
    assert_same(np.random.get_state(), global_rng)


def test_backend_holds_no_random_generator():
    backend = trained()
    for obj in (backend, backend._model, backend._optimizer):
        for value in vars(obj).values():
            assert not isinstance(value, (np.random.Generator, np.random.RandomState))


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_validation_does_not_change_the_training_trajectory(optimizer):
    with_eval, without = make_backend(optimizer), make_backend(optimizer)
    for step in range(6):
        batch = make_batch(seed=step)
        with with_eval.eval_mode():
            for seed in (50, 51):
                with_eval.eval_batch(*make_batch(seed=seed))
        assert with_eval.train_step(*batch) == without.train_step(*batch)
    assert_same(snapshot(with_eval), snapshot(without))


# --- read-only guard (D13) ------------------------------------------------


def test_trained_state_is_read_only_inside_eval_mode():
    backend = trained("adam")
    arrays = protected_arrays(backend)
    assert len(arrays) == 3 * len(backend._model.params)  # params, m, v
    with backend.eval_mode():
        assert not any(a.flags.writeable for a in arrays)
        with pytest.raises(ValueError, match="read-only"):
            backend._model.params["W1"][0, 0] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            backend._optimizer.v["b2"] += 1.0
    assert all(a.flags.writeable for a in arrays)


def test_protected_arrays_own_their_memory():
    backend = trained("adam")
    backend.load_state_dict(backend.state_dict())
    assert all(a.flags.owndata and a.base is None for a in protected_arrays(backend))


def test_original_writeable_flags_are_restored_after_an_exception():
    backend = trained("adam")
    backend._model.params["b1"].flags.writeable = False  # an array already read-only
    original = [a.flags.writeable for a in protected_arrays(backend)]
    with pytest.raises(RuntimeError, match="boom"):
        with backend.eval_mode():
            raise RuntimeError("boom")
    assert [a.flags.writeable for a in protected_arrays(backend)] == original
    assert not backend._model.params["b1"].flags.writeable
    assert not backend._in_eval
    backend._model.params["b1"].flags.writeable = True
    backend.train_step(*make_batch())  # training works again after leaving


def test_flags_are_restored_after_a_non_finite_evaluation():
    backend = trained("adam")
    with pytest.raises(NonFiniteError, match="evaluation logits"):
        with backend.eval_mode():
            backend.eval_batch(np.full((2, 4), 3e38, np.float32), np.array([0, 1]))
    assert all(a.flags.writeable for a in protected_arrays(backend))
    assert not backend._in_eval


class _FlagsThatRefuseProtection:
    owndata = True

    def __init__(self):
        object.__setattr__(self, "writeable", True)

    def __setattr__(self, key, value):
        if key == "writeable" and value is False:
            raise MemoryError("cannot protect")
        object.__setattr__(self, key, value)


class _Unprotectable:
    def __init__(self):
        self.flags = _FlagsThatRefuseProtection()


def test_flags_are_restored_if_protection_fails_halfway(monkeypatch):
    backend = trained("adam")
    arrays = protected_arrays(backend)
    real = backend._optimizer_arrays
    # Protection fails on the last item, after every real array became read-only.
    monkeypatch.setattr(backend, "_optimizer_arrays", lambda: {**real(), "x": _Unprotectable()})
    with pytest.raises(MemoryError):
        with backend.eval_mode():
            pytest.fail("the body must not run")
    assert all(a.flags.writeable for a in arrays)
    assert not backend._in_eval


# --- mode rules -----------------------------------------------------------


def test_training_is_rejected_inside_eval_mode():
    backend = trained()
    before = snapshot(backend)
    with backend.eval_mode():
        with pytest.raises(BackendUsageError, match="train_step"):
            backend.train_step(*make_batch())
        with pytest.raises(BackendUsageError, match="load_state_dict"):
            backend.load_state_dict(backend.state_dict())
    assert_same(snapshot(backend), before)


def test_eval_batch_requires_eval_mode():
    with pytest.raises(BackendUsageError, match="eval_mode"):
        trained().eval_batch(*make_batch())


def test_eval_mode_is_not_reentrant():
    backend = trained()
    with backend.eval_mode():
        with pytest.raises(BackendUsageError, match="reentrant"):
            with backend.eval_mode():
                pass
        # The failed inner entry did not end the outer evaluation.
        assert backend._in_eval
        assert not backend._model.params["W1"].flags.writeable
        backend.eval_batch(*make_batch())
    assert backend._model.params["W1"].flags.writeable
