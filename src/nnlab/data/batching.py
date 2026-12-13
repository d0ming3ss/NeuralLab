"""Deterministic mini-batches over one `Split`.

The order of an epoch comes from `streams.shuffle(epoch)`, a new generator keyed
by the epoch number, so it does not depend on which epochs were iterated before.
Arguments are checked when the function is called, not at the first batch.
"""

from collections.abc import Iterator
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from nnlab.data.dataset import Split
from nnlab.data.synthetic import DataError, require_int

Batch = tuple[NDArray[np.floating], NDArray[np.int64]]


class ShuffleStreams(Protocol):
    """`nnlab.training.seeding.RandomStreams` fits."""

    def shuffle(self, epoch: int) -> np.random.Generator: ...


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise DataError(f"{name} must be True or False, got {type(value).__name__} {value!r}")
    return value


def _check_split(split: Any, batch_size: Any) -> int:
    # A Split is never empty: its constructor rejects zero samples.
    if not isinstance(split, Split):
        raise DataError(f"split must be a Split, got {type(split).__name__}")
    return require_int(batch_size, "batch_size", minimum=1)


def epoch_order(
    num_samples: int, *, epoch: int, streams: ShuffleStreams, shuffle: bool = True
) -> NDArray[np.int64]:
    """The order in which epoch `epoch` (1-based) visits `num_samples` samples."""
    num_samples = require_int(num_samples, "num_samples", minimum=1)
    epoch = require_int(epoch, "epoch", minimum=1)
    if not _require_bool(shuffle, "shuffle"):
        return np.arange(num_samples, dtype=np.int64)
    return streams.shuffle(epoch).permutation(num_samples)


def training_batches(
    split: Split,
    batch_size: int,
    *,
    epoch: int,
    streams: ShuffleStreams,
    shuffle: bool = True,
    drop_last: bool = False,
) -> Iterator[Batch]:
    """One epoch of `(X, y)` batches, as new writeable copies.

    Every sample appears exactly once, and the last batch may be smaller. With
    `drop_last=True` that partial batch is left out; if this would leave no batch
    at all, it is an error.
    """
    batch_size = _check_split(split, batch_size)
    order = epoch_order(len(split), epoch=epoch, streams=streams, shuffle=shuffle)
    stop = len(split)
    if _require_bool(drop_last, "drop_last"):
        stop -= stop % batch_size
    if stop == 0:
        raise DataError(
            f"batch_size {batch_size} exceeds the {len(split)} samples and drop_last=True "
            "would leave no batch"
        )
    chunks = (order[start : start + batch_size] for start in range(0, stop, batch_size))
    return ((split.X[chunk], split.y[chunk]) for chunk in chunks)


def evaluation_batches(split: Split, batch_size: int) -> Iterator[Batch]:
    """All samples in stored order, as read-only views; the last batch may be smaller."""
    batch_size = _check_split(split, batch_size)
    return (
        (split.X[start : start + batch_size], split.y[start : start + batch_size])
        for start in range(0, len(split), batch_size)
    )
