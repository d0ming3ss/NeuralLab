"""Metric records and sample-weighted aggregation.

Mathematics, for batches b = 1..B with mean loss L_b, c_b correct predictions
and n_b samples:

    loss     = (sum_b L_b * n_b) / (sum_b n_b)
    accuracy = (sum_b c_b)       / (sum_b n_b)

Batches are weighted by their sample count, so a smaller last batch is handled
correctly. The loss sum is a Python float (IEEE float64), added one batch at a
time in the order given; nothing is rounded on the way. Counts are integers and
are kept next to the ratios, so totals can be recombined exactly.

Training metrics are RUNNING AVERAGES: each batch is measured with the weights
as they were at that step, while training keeps changing them. They are not an
evaluation of the final weights on the training set, and will not match one.

Validation and any later explicit test evaluation use the same `aggregate` /
`MetricAccumulator` code. This module never touches data or models.

Malformed values raise `MetricsError`; NaN, infinity and overflow raise
`NonFiniteError`.
"""

import dataclasses
import math
from collections.abc import Iterable, Mapping, Set
from numbers import Integral, Real
from typing import Any, Final

from nnlab.training.errors import NonFiniteError, TrainingError

# Counts must fit a signed 64-bit integer, so other JSON readers (Swift) can hold them.
MAX_COUNT: Final = 2**63 - 1
EVAL_SPLITS: Final = ("train", "val", "test")


class MetricsError(TrainingError, ValueError):
    """A metric value has the wrong type or range, or a collection is empty or malformed."""


# --- value checks ---------------------------------------------------------


def _count(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise MetricsError(f"{name} must be an integer, got {type(value).__name__} {value!r}")
    value = int(value)
    if not minimum <= value <= MAX_COUNT:
        raise MetricsError(f"{name} must be in [{minimum}, {MAX_COUNT}], got {value}")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise MetricsError(f"{name} must be a number, got {type(value).__name__} {value!r}")
    try:
        value = float(value)
    except OverflowError:
        raise NonFiniteError(f"{name} is too large for a float64") from None
    if not math.isfinite(value):
        raise NonFiniteError(f"{name} must be finite, got {value}")
    return value


def _non_negative(value: Any, name: str) -> float:
    value = _finite(value, name)
    if value < 0:
        raise MetricsError(f"{name} must be >= 0, got {value}")
    return value


def _correct(value: Any, samples: int) -> int:
    value = _count(value, "correct", minimum=0)
    if value > samples:
        raise MetricsError(f"correct ({value}) cannot exceed the sample count ({samples})")
    return value


# --- records --------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class BatchMetrics:
    """One batch: mean `loss`, number of `correct` predictions and `size`."""

    loss: float
    correct: int
    size: int
    accuracy: float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "loss", _finite(self.loss, "loss"))
        set_(self, "size", _count(self.size, "size", minimum=1))
        set_(self, "correct", _correct(self.correct, self.size))
        set_(self, "accuracy", self.correct / self.size)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AggregateMetrics:
    """The combination of one or more batches (see the module docstring)."""

    loss: float
    correct: int
    samples: int
    batches: int
    accuracy: float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "loss", _finite(self.loss, "loss"))
        set_(self, "samples", _count(self.samples, "samples", minimum=1))
        set_(self, "correct", _correct(self.correct, self.samples))
        set_(self, "batches", _count(self.batches, "batches", minimum=1))
        if self.batches > self.samples:
            raise MetricsError(f"batches ({self.batches}) cannot exceed samples ({self.samples})")
        set_(self, "accuracy", self.correct / self.samples)


@dataclasses.dataclass(frozen=True, kw_only=True)
class EpochMetrics:
    """Running training metrics of one epoch (1-based). `duration_s` is supplied by the caller.

    `samples_per_s` is None when the duration is zero.
    """

    epoch: int
    loss: float
    correct: int
    samples: int
    batches: int
    duration_s: float
    learning_rate: float
    accuracy: float = dataclasses.field(init=False)
    samples_per_s: float | None = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "epoch", _count(self.epoch, "epoch", minimum=1))
        totals = AggregateMetrics(
            loss=self.loss, correct=self.correct, samples=self.samples, batches=self.batches
        )
        for name in ("loss", "correct", "samples", "batches", "accuracy"):
            set_(self, name, getattr(totals, name))
        set_(self, "duration_s", _non_negative(self.duration_s, "duration_s"))
        set_(self, "learning_rate", _finite(self.learning_rate, "learning_rate"))
        if self.learning_rate <= 0:
            raise MetricsError(f"learning_rate must be > 0, got {self.learning_rate}")
        rate = None
        if self.duration_s > 0:
            rate = _finite(self.samples / self.duration_s, "samples_per_s")
        set_(self, "samples_per_s", rate)

    @classmethod
    def from_aggregate(
        cls, totals: AggregateMetrics, *, epoch: int, duration_s: float, learning_rate: float
    ) -> "EpochMetrics":
        return cls(
            epoch=epoch, loss=totals.loss, correct=totals.correct, samples=totals.samples,
            batches=totals.batches, duration_s=duration_s, learning_rate=learning_rate,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalMetrics:
    """One evaluation pass over a split. Epoch 0 means before training."""

    split: str
    epoch: int
    loss: float
    correct: int
    samples: int
    duration_s: float
    accuracy: float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        if not isinstance(self.split, str) or self.split not in EVAL_SPLITS:
            raise MetricsError(f"split must be one of {list(EVAL_SPLITS)}, got {self.split!r}")
        set_(self, "epoch", _count(self.epoch, "epoch", minimum=0))
        set_(self, "loss", _finite(self.loss, "loss"))
        set_(self, "samples", _count(self.samples, "samples", minimum=1))
        set_(self, "correct", _correct(self.correct, self.samples))
        set_(self, "duration_s", _non_negative(self.duration_s, "duration_s"))
        set_(self, "accuracy", self.correct / self.samples)

    @classmethod
    def from_aggregate(
        cls, totals: AggregateMetrics, *, split: str, epoch: int, duration_s: float
    ) -> "EvalMetrics":
        return cls(
            split=split, epoch=epoch, loss=totals.loss, correct=totals.correct,
            samples=totals.samples, duration_s=duration_s,
        )


# --- aggregation ----------------------------------------------------------


class MetricAccumulator:
    """Running totals over batches. A rejected update leaves the totals unchanged."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Discard everything accumulated so far, for example at the start of an epoch."""
        self._loss_sum = 0.0
        self._correct = 0
        self._samples = 0
        self._batches = 0

    @property
    def loss_sum(self) -> float:
        return self._loss_sum

    @property
    def correct(self) -> int:
        return self._correct

    @property
    def samples(self) -> int:
        return self._samples

    @property
    def batches(self) -> int:
        return self._batches

    def add(self, batch: BatchMetrics) -> None:
        """Add a batch given by its mean loss."""
        if not isinstance(batch, BatchMetrics):
            raise MetricsError(f"expected BatchMetrics, got {type(batch).__name__}")
        self.add_sum(loss_sum=batch.loss * batch.size, correct=batch.correct, size=batch.size)

    def add_sum(self, *, loss_sum: float, correct: int, size: int) -> None:
        """Add a batch given by the SUM of its per-sample losses."""
        loss_sum = _finite(loss_sum, "loss contribution")
        size = _count(size, "size", minimum=1)
        correct = _correct(correct, size)
        total = _finite(self._loss_sum + loss_sum, "accumulated loss")
        samples = _count(self._samples + size, "accumulated sample count", minimum=1)
        self._loss_sum = total
        self._correct += correct
        self._samples = samples
        self._batches += 1

    def snapshot(self) -> AggregateMetrics:
        """The metrics so far. Does not change the accumulator; fails if it is empty."""
        if self._batches == 0:
            raise MetricsError("no batches have been accumulated")
        return AggregateMetrics(
            loss=self._loss_sum / self._samples,
            correct=self._correct,
            samples=self._samples,
            batches=self._batches,
        )


def aggregate(batches: Iterable[BatchMetrics]) -> AggregateMetrics:
    """Combine batches in iteration order. The input is not modified.

    Sets and mappings are rejected because they have no meaningful batch order.
    """
    if isinstance(batches, (str, bytes, Set, Mapping)) or not isinstance(batches, Iterable):
        raise MetricsError(
            f"batches must be an ordered iterable of BatchMetrics, got {type(batches).__name__}"
        )
    totals = MetricAccumulator()
    for batch in batches:
        totals.add(batch)
    return totals.snapshot()
