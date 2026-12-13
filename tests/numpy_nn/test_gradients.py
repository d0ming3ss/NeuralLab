"""Numerical gradient checks. Run with `pytest -s` to see per-tensor errors."""

import numpy as np
import pytest

from gradcheck import TOLERANCE, check_gradients
from nnlab.numpy_nn import activations
from nnlab.numpy_nn.model import MLP

PARAMETER_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]

# A perturbation of h = 1e-5 moves a pre-activation by about |layer input| * h,
# under 1e-4 here, so a 1e-3 margin keeps every ReLU on its side of the kink.
KINK_MARGIN = 1e-3
MAX_DRAWS = 100


def min_distance_to_kink(model: MLP, x: np.ndarray) -> float:
    return min(float(np.abs(z).min()) for z in model._propagate(x)[1][:-1])


def small_problem(seed: int = 0):
    """A 6-5-4-3 network: same depth as the real one, small enough to check fully.

    Problems are drawn from one seeded generator, and a draw with any hidden
    pre-activation within KINK_MARGIN of zero is replaced by the next draw.
    The result is deterministic per seed. If the checker still met a kink it
    would raise KinkCrossingError, never report a tolerance failure.
    """
    rng = np.random.default_rng(seed)
    for _ in range(MAX_DRAWS):
        model = MLP((6, 5, 4, 3), rng=rng, dtype=np.float64)
        for name in ("b1", "b2", "b3"):  # non-zero biases make the check more general
            model.params[name][...] = rng.normal(scale=0.1, size=model.params[name].shape)
        x = rng.normal(size=(8, 6))
        y = rng.integers(0, 3, size=8)
        if min_distance_to_kink(model, x) >= KINK_MARGIN:
            return model, x, y
    raise RuntimeError(f"no problem with kink margin {KINK_MARGIN} in {MAX_DRAWS} draws (seed {seed})")


def report(title: str, errors: dict[str, float]) -> None:
    print(f"\n{title}")
    for name, error in errors.items():
        print(f"  {name}: {error:.3e}")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_test_problem_exercises_relu_away_from_kinks(seed):
    model, x, _ = small_problem(seed)
    assert min_distance_to_kink(model, x) >= KINK_MARGIN
    for z in model._propagate(x)[1][:-1]:
        assert (z > 0).any() and (z < 0).any()


def test_no_false_failures_over_300_problems():
    """Correct gradients must pass on every problem, not only on chosen seeds."""
    failures = {}
    for seed in range(300):
        model, x, y = small_problem(seed)
        model.loss_and_gradients(x, y)
        errors = check_gradients(model, x, y, model.grads)
        if max(errors.values()) >= TOLERANCE:
            failures[seed] = errors
    assert not failures, failures


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_parameter_of_small_network(seed):
    model, x, y = small_problem(seed)
    model.loss_and_gradients(x, y)
    errors = check_gradients(model, x, y, model.grads)
    report(f"small network 6-5-4-3, all parameters, seed {seed}", errors)
    assert list(errors) == PARAMETER_NAMES
    assert max(errors.values()) < TOLERANCE, errors


def test_sampled_parameters_of_full_network():
    rng = np.random.default_rng(0)
    model = MLP(rng=rng, dtype=np.float64)
    x = rng.random((4, 784))
    y = rng.integers(0, 10, size=4)
    model.loss_and_gradients(x, y)
    errors = check_gradients(model, x, y, model.grads, samples_per_tensor=40)
    report("full network 784-128-64-10, sampled parameters", errors)
    assert max(errors.values()) < TOLERANCE, errors


@pytest.mark.parametrize("name", PARAMETER_NAMES)
def test_detects_one_slightly_wrong_entry(name):
    model, x, y = small_problem()
    model.loss_and_gradients(x, y)
    wrong = {key: value.copy() for key, value in model.grads.items()}
    index = np.unravel_index(np.argmax(np.abs(wrong[name])), wrong[name].shape)
    wrong[name][index] *= 1.001
    errors = check_gradients(model, x, y, wrong)
    assert errors[name] > 100 * TOLERANCE
    assert all(error < TOLERANCE for key, error in errors.items() if key != name)


def test_detects_backpropagation_that_ignores_relu(monkeypatch):
    monkeypatch.setattr(activations, "relu_derivative", np.ones_like)
    model, x, y = small_problem()
    model.loss_and_gradients(x, y)
    errors = check_gradients(model, x, y, model.grads)
    assert errors["W1"] > 1e-2 and errors["W2"] > 1e-2
