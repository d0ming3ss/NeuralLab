import numpy as np
import pytest

from nnlab.numpy_nn.model import MLP
from nnlab.numpy_nn.optimizers import SGD, Adam


def test_sgd_update():
    weights = np.array([1.0, -2.0])
    params = {"w": weights}
    SGD(learning_rate=0.1).step(params, {"w": np.array([0.5, -4.0])})
    np.testing.assert_allclose(params["w"], [0.95, -1.6])
    assert params["w"] is weights  # updated in place


def test_adam_defaults():
    optimizer = Adam()
    assert (optimizer.beta1, optimizer.beta2, optimizer.eps) == (0.9, 0.999, 1e-8)


def test_adam_two_steps_by_hand():
    params = {"w": np.array([1.0])}
    optimizer = Adam(learning_rate=0.1)

    optimizer.step(params, {"w": np.array([1.0])})
    # t=1: m=0.1, v=0.001; bias-corrected both equal 1
    first = 1.0 - 0.1 * 1.0 / (1.0 + 1e-8)
    np.testing.assert_allclose(params["w"], first, rtol=1e-12)

    optimizer.step(params, {"w": np.array([-2.0])})
    # t=2: m = 0.9*0.1 - 0.2 = -0.11, v = 0.999*0.001 + 0.004 = 0.004999
    m_hat = -0.11 / 0.19
    v_hat = 0.004999 / 0.001999
    np.testing.assert_allclose(params["w"], first - 0.1 * m_hat / (v_hat**0.5 + 1e-8), rtol=1e-12)

    assert optimizer.t == 2
    np.testing.assert_allclose(optimizer.m["w"], -0.11)
    np.testing.assert_allclose(optimizer.v["w"], 0.004999)


def test_adam_keeps_separate_state_per_parameter():
    params = {"a": np.zeros(1), "b": np.zeros(1)}
    optimizer = Adam()
    optimizer.step(params, {"a": np.array([1.0]), "b": np.array([-3.0])})
    np.testing.assert_allclose(optimizer.m["a"], 0.1)
    np.testing.assert_allclose(optimizer.m["b"], -0.3)


def test_adam_reset():
    optimizer = Adam()
    optimizer.step({"w": np.zeros(2)}, {"w": np.ones(2)})
    with pytest.raises(ValueError):
        optimizer.step({"w": np.zeros(3)}, {"w": np.ones(3)})
    assert optimizer.t == 1  # a rejected step leaves the state untouched
    optimizer.reset()
    optimizer.step({"w": np.zeros(3)}, {"w": np.ones(3)})
    assert optimizer.t == 1


@pytest.mark.parametrize("optimizer", [SGD(), Adam()])
@pytest.mark.parametrize(
    "grads",
    [{"a": np.ones(2)}, {"a": np.ones(2), "b": np.ones(3)}],
    ids=["missing name", "wrong shape"],
)
def test_mismatched_gradients_change_nothing(optimizer, grads):
    params = {"a": np.zeros(2), "b": np.zeros(2)}
    with pytest.raises(ValueError):
        optimizer.step(params, grads)
    assert not params["a"].any() and not params["b"].any()


@pytest.mark.parametrize("cls", [SGD, Adam])
@pytest.mark.parametrize("learning_rate", [0, -1, np.nan, np.inf])
def test_invalid_learning_rate(cls, learning_rate):
    with pytest.raises(ValueError):
        cls(learning_rate=learning_rate)


@pytest.mark.parametrize("kwargs", [{"beta1": 1.0}, {"beta2": -0.1}, {"eps": 0}])
def test_invalid_adam_settings(kwargs):
    with pytest.raises(ValueError):
        Adam(**kwargs)


def overfit(optimizer, steps: int) -> tuple[MLP, list[float], np.ndarray, np.ndarray]:
    """Memorize 64 random synthetic samples with the full-size network."""
    rng = np.random.default_rng(0)
    x = rng.random((64, 784), dtype=np.float32)
    y = rng.integers(0, 10, size=64)
    model = MLP(rng=1)
    history = []
    for _ in range(steps):
        history.append(model.loss_and_gradients(x, y))
        optimizer.step(model.params, model.grads)
    return model, history, x, y


@pytest.mark.parametrize("optimizer_factory", [lambda: SGD(0.1), lambda: Adam(1e-3)], ids=["sgd", "adam"])
def test_overfits_synthetic_batch(optimizer_factory):
    model, history, x, y = overfit(optimizer_factory(), steps=300)
    print(f"\nloss {history[0]:.4f} -> {history[-1]:.6f}")
    assert history[-1] < 0.01
    np.testing.assert_array_equal(model.predict(x), y)
    assert all(p.dtype == np.float32 for p in model.params.values())


@pytest.mark.parametrize("optimizer_factory", [lambda: SGD(0.1), lambda: Adam(1e-3)], ids=["sgd", "adam"])
def test_training_steps_are_deterministic(optimizer_factory):
    first, first_history, *_ = overfit(optimizer_factory(), steps=20)
    second, second_history, *_ = overfit(optimizer_factory(), steps=20)
    assert first_history == second_history
    for name, value in first.params.items():
        np.testing.assert_array_equal(value, second.params[name])
