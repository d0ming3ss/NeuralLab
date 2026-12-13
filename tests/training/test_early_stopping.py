"""Model selection and early stopping (D6)."""

import pytest

from nnlab.training.config import EarlyStoppingConfig
from nnlab.training.early_stopping import ModelSelector, SelectionError
from nnlab.training.errors import NonFiniteError


def feed(selector, values, start=1):
    return [selector.update(v, e) for e, v in enumerate(values, start=start)]


def test_defaults_monitor_val_loss_with_stopping_disabled():
    selector = ModelSelector.from_config(EarlyStoppingConfig())
    assert (selector.monitor, selector.mode, selector.patience, selector.min_delta) == (
        "val_loss", "min", None, 0.0)
    assert not selector.enabled
    decisions = feed(selector, [1.0] + [2.0] * 50)  # never improves again, never stops
    assert not any(d.should_stop for d in decisions)
    assert selector.best_epoch == 1 and selector.bad_rounds == 50


def test_first_value_always_improves():
    decision = ModelSelector().update(123.0, 1)
    assert decision.improved and decision.best_epoch == 1 and decision.best_value == 123.0


def test_ties_keep_the_earliest_best_epoch():
    selector = ModelSelector()
    decisions = feed(selector, [1.0, 0.5, 0.5, 0.5])
    assert [d.improved for d in decisions] == [True, True, False, False]
    assert selector.best_epoch == 2 and selector.bad_rounds == 2


def test_max_mode_ties_also_keep_the_earliest_epoch():
    selector = ModelSelector("val_accuracy")
    decisions = feed(selector, [0.5, 0.8, 0.8, 0.7, 0.9])
    assert [d.improved for d in decisions] == [True, True, False, False, True]
    assert selector.best_epoch == 5 and selector.mode == "max"


@pytest.mark.parametrize("mode_monitor, best, boundary, beyond", [
    ("val_loss", 1.0, 0.9, 0.8999),      # needs value < best - min_delta
    ("val_accuracy", 0.5, 0.6, 0.6001),  # needs value > best + min_delta
])
def test_min_delta_boundary_is_strict(mode_monitor, best, boundary, beyond):
    selector = ModelSelector(mode_monitor, min_delta=0.1)
    selector.update(best, 1)
    assert not selector.update(boundary, 2).improved     # exactly min_delta: not enough
    assert selector.update(beyond, 3).improved
    assert selector.best_epoch == 3


def test_patience_counts_rounds_and_stops_exactly_at_the_limit():
    selector = ModelSelector(patience=2)
    d = feed(selector, [1.0, 1.1, 1.2])
    assert [x.should_stop for x in d] == [False, False, True]
    assert d[-1].bad_rounds == 2 and d[-1].best_epoch == 1


def test_an_improvement_resets_the_patience_counter():
    selector = ModelSelector(patience=2)
    d = feed(selector, [1.0, 1.1, 0.9, 1.0, 1.0])
    assert [x.bad_rounds for x in d] == [0, 1, 0, 1, 2]
    assert [x.should_stop for x in d] == [False, False, False, False, True]


def test_patience_counts_validation_rounds_not_epochs():
    selector = ModelSelector(patience=2)
    selector.update(1.0, 2)
    assert not selector.update(1.0, 4).should_stop
    assert selector.update(1.0, 6).should_stop  # two bad ROUNDS, four epochs later


@pytest.mark.parametrize("epoch", [0, -1, True, 1.0])
def test_epoch_zero_baseline_and_bad_epochs_are_rejected(epoch):
    selector = ModelSelector()
    with pytest.raises(SelectionError):
        selector.update(0.5, epoch)
    assert selector.best_epoch is None


def test_epochs_must_increase_and_rejection_changes_nothing():
    selector = ModelSelector()
    selector.update(1.0, 3)
    before = selector.state_dict()
    with pytest.raises(SelectionError):
        selector.update(0.1, 3)
    assert selector.state_dict() == before


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_values_fail_fast(value):
    selector = ModelSelector()
    with pytest.raises(NonFiniteError):
        selector.update(value, 1)
    assert selector.last_epoch is None


@pytest.mark.parametrize("kwargs", [
    {"monitor": "train_loss"}, {"monitor": "val_loss", "mode": "max"},
    {"patience": 0}, {"patience": True}, {"min_delta": -0.1}, {"min_delta": float("nan")},
])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(SelectionError):
        ModelSelector(**kwargs)


def test_state_round_trip_continues_identically():
    a, b = ModelSelector(patience=3, min_delta=0.01), ModelSelector(patience=3, min_delta=0.01)
    feed(a, [1.0, 0.8, 0.85])
    b.load_state_dict(a.state_dict())
    assert a.update(0.9, 4) == b.update(0.9, 4)
    assert a.state_dict() == b.state_dict()


@pytest.mark.parametrize("change", [
    {"patience": 5}, {"monitor": "val_accuracy"}, {"bad_rounds": -1},
    {"best_epoch": 9}, {"best_value": float("nan")}, {"extra": 1},
])
def test_invalid_state_is_rejected_without_changes(change):
    selector = ModelSelector(patience=3)
    feed(selector, [1.0, 1.2])
    state = {**selector.state_dict(), **change}
    before = selector.state_dict()
    with pytest.raises((SelectionError, NonFiniteError)):
        selector.load_state_dict(state)
    assert selector.state_dict() == before
