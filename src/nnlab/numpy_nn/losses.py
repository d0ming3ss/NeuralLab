"""Mean cross-entropy computed directly from logits.

For logits Z of shape (N, K) and integer labels y of shape (N,):
    L = -(1/N) sum_i log softmax(Z_i)[y_i]
"""

import numpy as np
from numpy.typing import NDArray

from nnlab.numpy_nn.activations import Array, log_softmax, softmax


def _validate(logits: Array, labels: NDArray[np.integer]) -> None:
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError(f"logits must have shape (N, K) with N, K >= 1, got {logits.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"labels must be integers, got dtype {labels.dtype}")
    if labels.shape != (logits.shape[0],):
        raise ValueError(f"labels must have shape ({logits.shape[0]},), got {labels.shape}")
    # Checked explicitly: NumPy would silently accept negative indices.
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError(f"labels must lie in [0, {logits.shape[1] - 1}]")


def cross_entropy(logits: Array, labels: NDArray[np.integer]) -> float:
    """Mean cross-entropy over the batch."""
    _validate(logits, labels)
    log_probs = log_softmax(logits)
    return float(-np.mean(log_probs[np.arange(labels.size), labels]))


def cross_entropy_grad(logits: Array, labels: NDArray[np.integer]) -> Array:
    """dL/dZ = (softmax(Z) - onehot(y)) / N, shape (N, K)."""
    _validate(logits, labels)
    grad = softmax(logits)
    grad[np.arange(labels.size), labels] -= 1
    grad /= labels.size
    return grad
