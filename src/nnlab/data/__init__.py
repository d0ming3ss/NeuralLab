"""Synthetic data shared by all backends.

This package imports only NumPy, the standard library and itself
(`tests/test_boundaries.py`). It takes configurations and random streams as
arguments, so it does not import `nnlab.training`:

    dataset = build_dataset(config.data, RandomStreams.from_config(config))
"""

from nnlab.data.batching import epoch_order, evaluation_batches, training_batches
from nnlab.data.dataset import (
    Dataset,
    Split,
    build_dataset,
    split_sizes,
    stratified_split_indices,
)
from nnlab.data.synthetic import DataError, class_counts, gaussian_blobs, spirals

__all__ = [
    "DataError",
    "Dataset",
    "Split",
    "build_dataset",
    "class_counts",
    "epoch_order",
    "evaluation_batches",
    "gaussian_blobs",
    "spirals",
    "split_sizes",
    "stratified_split_indices",
    "training_batches",
]
