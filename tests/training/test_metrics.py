"""Sample-weighted metric aggregation."""

import dataclasses
import math

import numpy as np
import pytest

from nnlab.training.errors import NonFiniteError, TrainingError
from nnlab.training.metrics import (
    MAX_COUNT,
    AggregateMetrics,
    BatchMetrics,
    EpochMetrics,
    EvalMetrics,
    MetricAccumulator,
    MetricsError,
    aggregate,
)

BAD_NUMBERS = [True, False, np.bool_(True), "1", None, [1.0], 1j]
NON_FINITE = [float("nan"), float("inf"), float("-inf"), np.float32("nan"), np.float64("inf")]


def batch(loss=1.0, correct=1, size=2):
    return BatchMetrics(loss=loss, correct=correct, size=size)


def uneven():
    return [batch(1.0, 4, 4), batch(2.0, 1, 4), batch(7.0, 0, 2)]


# --- batches --------------------------------------------------------------


def test_batch_metrics_normalizes_types():
    result = BatchMetrics(loss=np.float32(0.5), correct=np.int64(3), size=np.int64(4))
    assert (type(result.loss), type(result.correct), type(result.size)) == (float, int, int)
    assert result.accuracy == 0.75
    assert batch(loss=2, correct=0).loss == 2.0


@pytest.mark.parametrize("size", [0, -1, 1.0, 2.5, True, "2", None, MAX_COUNT + 1])
def test_batch_size_must_be_a_positive_integer(size):
    with pytest.raises(MetricsError, match="size"):
        batch(correct=0, size=size)


@pytest.mark.parametrize("correct", [-1, 3, 1.0, True, "1", None])
def test_correct_must_be_an_integer_within_the_size(correct):
    with pytest.raises(MetricsError, match="correct"):
        batch(correct=correct, size=2)


def test_correct_may_equal_zero_or_the_size():
    assert batch(correct=0, size=2).accuracy == 0.0
    assert batch(correct=2, size=2).accuracy == 1.0


@pytest.mark.parametrize("loss", BAD_NUMBERS)
def test_loss_must_be_a_number(loss):
    with pytest.raises(MetricsError, match="loss"):
        batch(loss=loss)


@pytest.mark.parametrize("loss", NON_FINITE + [10**400])
def test_loss_must_be_finite(loss):
    with pytest.raises(NonFiniteError, match="loss"):
        batch(loss=loss)


def test_metrics_errors_belong_to_the_training_family():
    assert issubclass(MetricsError, TrainingError) and issubclass(MetricsError, ValueError)


def test_records_are_immutable():
    record = batch()
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.loss = 0.0


# --- aggregation ----------------------------------------------------------


def test_loss_is_weighted_by_sample_count():
    totals = aggregate(uneven())
    assert totals.loss == (1.0 * 4 + 2.0 * 4 + 7.0 * 2) / 10 == 2.6
    assert totals.loss != pytest.approx((1.0 + 2.0 + 7.0) / 3)
    assert (totals.correct, totals.samples, totals.batches) == (5, 10, 3)


def test_accuracy_is_total_correct_over_total_samples():
    totals = aggregate(uneven())
    assert totals.accuracy == 5 / 10
    assert totals.accuracy != pytest.approx((1.0 + 0.25 + 0.0) / 3)


@pytest.mark.parametrize("batch_size", [1, 7, 64, 100])
def test_aggregation_matches_the_whole_collection_for_any_batch_size(batch_size):
    rng = np.random.default_rng(0)
    losses = rng.exponential(size=100)
    hits = rng.integers(0, 2, size=100)
    batches = [
        batch(
            loss=losses[i : i + batch_size].mean(),
            correct=hits[i : i + batch_size].sum(),
            size=len(losses[i : i + batch_size]),
        )
        for i in range(0, 100, batch_size)
    ]
    totals = aggregate(batches)
    assert totals.loss == pytest.approx(losses.mean(), rel=1e-12)
    assert totals.correct == hits.sum() and totals.samples == 100


def test_incremental_and_whole_collection_results_are_identical():
    batches = [batch(loss=0.1 * i, correct=1, size=1 + i % 3) for i in range(1, 50)]
    running = MetricAccumulator()
    for item in batches:
        running.add(item)
        running.snapshot()
    assert running.snapshot() == aggregate(batches) == aggregate(iter(batches))


def test_add_sum_is_the_same_aggregation():
    from_sums = MetricAccumulator()
    for item in uneven():
        from_sums.add_sum(loss_sum=item.loss * item.size, correct=item.correct, size=item.size)
    assert from_sums.snapshot() == aggregate(uneven())


def test_accumulation_is_in_float64():
    totals = MetricAccumulator()
    totals.add(batch(loss=np.float32(1.0), correct=0, size=1))
    totals.add(batch(loss=np.float32(1e-9), correct=0, size=1))
    assert np.float32(1.0) + np.float32(1e-9) == np.float32(1.0)
    assert type(totals.loss_sum) is float
    assert totals.loss_sum == 1.0 + float(np.float32(1e-9)) > 1.0


def test_values_are_added_in_order_without_rounding():
    losses = [0.1, 0.2, 0.3]
    expected = 0.0
    for value in losses:
        expected += value
    totals = aggregate([batch(loss=v, correct=0, size=1) for v in losses])
    assert totals.loss == expected / 3


def test_aggregate_does_not_modify_or_reorder_its_input():
    batches = uneven()
    originals = list(batches)
    values = [dataclasses.astuple(b) for b in batches]
    aggregate(batches)
    assert all(a is b for a, b in zip(batches, originals))
    assert [dataclasses.astuple(b) for b in batches] == values


@pytest.mark.parametrize("empty", [[], (), iter([])])
def test_empty_collections_are_rejected(empty):
    with pytest.raises(MetricsError, match="no batches"):
        aggregate(empty)


@pytest.mark.parametrize("bad", [None, 3, "ab", {batch()}, {1: batch()}, batch()])
def test_malformed_collections_are_rejected(bad):
    with pytest.raises(MetricsError):
        aggregate(bad)


@pytest.mark.parametrize("item", [None, (1.0, 1, 2), {"loss": 1.0, "correct": 1, "size": 2}])
def test_malformed_items_are_rejected(item):
    with pytest.raises(MetricsError, match="BatchMetrics"):
        aggregate([batch(), item])


# --- overflow and rejected updates ----------------------------------------


def assert_rejected_without_change(totals, error, update):
    before = (totals.loss_sum, totals.correct, totals.samples, totals.batches)
    with pytest.raises(error):
        update()
    assert (totals.loss_sum, totals.correct, totals.samples, totals.batches) == before


def test_loss_contribution_overflow_is_an_error():
    totals = MetricAccumulator()
    totals.add(batch())
    huge = batch(loss=1e308, correct=0, size=10)
    assert_rejected_without_change(totals, NonFiniteError, lambda: totals.add(huge))


def test_loss_sum_overflow_is_an_error():
    totals = MetricAccumulator()
    totals.add(batch(loss=1e308, correct=0, size=1))
    again = batch(loss=1e308, correct=0, size=1)
    assert_rejected_without_change(totals, NonFiniteError, lambda: totals.add(again))
    assert math.isfinite(totals.snapshot().loss)


def test_sample_count_overflow_is_an_error():
    totals = MetricAccumulator()
    totals.add_sum(loss_sum=1.0, correct=0, size=MAX_COUNT)
    assert_rejected_without_change(
        totals, MetricsError, lambda: totals.add_sum(loss_sum=1.0, correct=0, size=1)
    )


@pytest.mark.parametrize(
    "loss_sum, correct, size, error",
    [
        (float("nan"), 0, 1, NonFiniteError),
        (float("inf"), 0, 1, NonFiniteError),
        (True, 0, 1, MetricsError),
        (1.0, 2, 1, MetricsError),
        (1.0, -1, 1, MetricsError),
        (1.0, 0, 0, MetricsError),
    ],
)
def test_invalid_updates_leave_the_totals_unchanged(loss_sum, correct, size, error):
    totals = MetricAccumulator()
    totals.add(batch())
    assert_rejected_without_change(
        totals, error, lambda: totals.add_sum(loss_sum=loss_sum, correct=correct, size=size)
    )


# --- snapshot and reset ---------------------------------------------------


def test_snapshot_does_not_change_the_accumulator_or_follow_later_updates():
    totals = MetricAccumulator()
    totals.add(batch(1.0, 1, 2))
    first = totals.snapshot()
    assert totals.snapshot() == first
    totals.add(batch(3.0, 2, 2))
    assert (first.loss, first.samples, first.batches) == (1.0, 2, 1)
    assert totals.snapshot().loss == 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.loss = 0.0


def test_reset_discards_everything():
    totals = MetricAccumulator()
    for item in uneven():
        totals.add(item)
    totals.reset()
    assert (totals.loss_sum, totals.correct, totals.samples, totals.batches) == (0.0, 0, 0, 0)
    with pytest.raises(MetricsError, match="no batches"):
        totals.snapshot()
    totals.add(batch(5.0, 1, 1))
    assert totals.snapshot() == aggregate([batch(5.0, 1, 1)])


# --- epoch and evaluation records -----------------------------------------


def test_epoch_metrics_from_aggregate():
    record = EpochMetrics.from_aggregate(
        aggregate(uneven()), epoch=2, duration_s=4.0, learning_rate=0.01
    )
    assert dataclasses.asdict(record) == {
        "epoch": 2, "loss": 2.6, "correct": 5, "samples": 10, "batches": 3,
        "duration_s": 4.0, "learning_rate": 0.01, "accuracy": 0.5, "samples_per_s": 2.5,
    }


def test_zero_duration_has_no_throughput():
    totals = aggregate(uneven())
    record = EpochMetrics.from_aggregate(totals, epoch=1, duration_s=0.0, learning_rate=0.1)
    assert record.samples_per_s is None
    with pytest.raises(NonFiniteError, match="samples_per_s"):
        EpochMetrics.from_aggregate(totals, epoch=1, duration_s=5e-324, learning_rate=0.1)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"epoch": 0}, MetricsError),
        ({"duration_s": -1.0}, MetricsError),
        ({"duration_s": float("nan")}, NonFiniteError),
        ({"learning_rate": 0.0}, MetricsError),
        ({"learning_rate": float("inf")}, NonFiniteError),
    ],
)
def test_epoch_metrics_validation(change, error):
    arguments = {"epoch": 1, "duration_s": 1.0, "learning_rate": 0.1, **change}
    with pytest.raises(error):
        EpochMetrics.from_aggregate(aggregate(uneven()), **arguments)


@pytest.mark.parametrize("split", ["val", "test"])
def test_validation_and_test_evaluation_use_the_same_aggregation(split):
    record = EvalMetrics.from_aggregate(
        aggregate(uneven()), split=split, epoch=0, duration_s=0.5
    )
    assert (record.loss, record.accuracy, record.correct, record.samples) == (2.6, 0.5, 5, 10)
    assert record.split == split


@pytest.mark.parametrize("change", [{"split": "holdout"}, {"split": None}, {"epoch": -1}])
def test_eval_metrics_validation(change):
    arguments = {"split": "val", "epoch": 1, "duration_s": 1.0, **change}
    with pytest.raises(MetricsError):
        EvalMetrics.from_aggregate(aggregate(uneven()), **arguments)


@pytest.mark.parametrize("change", [{"batches": 11}, {"batches": 0}, {"correct": 11}])
def test_aggregate_record_consistency(change):
    with pytest.raises(MetricsError):
        AggregateMetrics(**{"loss": 1.0, "correct": 5, "samples": 10, "batches": 3, **change})
