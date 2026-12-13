"""Numerical gradient checking with central finite differences (float64 only).

Error measure
-------------
Each entry is judged by

    error = |a - n| / max(|a|, |n|, floor),   floor = SCALE_FLOOR * max(1, |L|)

where a is the analytic gradient, n = (L(theta + h) - L(theta - h)) / 2h, and
L is the loss at the unperturbed parameters.

The central difference has two error sources:
- Truncation, about h^2 |L'''| / 6. It scales with the gradient itself, so a
  relative measure handles it.
- Rounding. Each float64 loss carries an absolute error of a few ulps of |L|,
  so n carries roughly k * eps * |L| / h, with eps = 2.2e-16 and h = 1e-5:
  about 2e-11 * k * |L|, whatever the size of the gradient. (Observed on the
  small test problem: at most ~2e-11 with |L| ~ 1.)

Under a purely relative measure, rounding alone gives 2e-11 / |g|, which
passes TOLERANCE = 1e-6 only when |g| > ~2e-5, so correct but small gradients
fail. With SCALE_FLOOR = 1e-4, entries smaller than floor are judged on
absolute error, allowed TOLERANCE * floor = 1e-10 per unit of loss: about five
times the rounding noise, and far below the error of any real backpropagation
bug. Entries larger than floor are judged on pure relative error, as before.
The floor grows with |L| because the rounding noise does.
"""

import numpy as np

from nnlab.numpy_nn.losses import cross_entropy
from nnlab.numpy_nn.model import MLP

STEP = 1e-5
TOLERANCE = 1e-6
SCALE_FLOOR = 1e-4


class KinkCrossingError(AssertionError):
    """A finite-difference perturbation flipped a ReLU: the check is invalid there."""


def _loss_and_pattern(model: MLP, x: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
    pre_activations = model._propagate(x)[1]
    return cross_entropy(pre_activations[-1], y), [z > 0 for z in pre_activations[:-1]]


def numerical_gradient(
    model: MLP, x: np.ndarray, y: np.ndarray, name: str, indices: list[tuple[int, ...]] | None = None
) -> dict[tuple[int, ...], float]:
    """(L(theta + h) - L(theta - h)) / 2h for the chosen entries (default: all).

    Raises KinkCrossingError if a perturbation flips any ReLU: the finite
    difference would straddle a kink and be meaningless. Entries are never
    silently skipped.
    """
    assert model.dtype == np.float64
    param = model.params[name]
    _, base_pattern = _loss_and_pattern(model, x, y)
    result = {}
    for index in indices if indices is not None else list(np.ndindex(param.shape)):
        original = param[index]
        losses = []
        for sign in (1, -1):
            param[index] = original + sign * STEP
            loss, pattern = _loss_and_pattern(model, x, y)
            param[index] = original
            if not all(np.array_equal(a, b) for a, b in zip(base_pattern, pattern)):
                raise KinkCrossingError(f"perturbing {name}{index} crosses a ReLU kink")
            losses.append(loss)
        result[index] = (losses[0] - losses[1]) / (2 * STEP)
    return result


def relative_error(analytic: np.ndarray, numeric: np.ndarray, floor: float = SCALE_FLOOR) -> float:
    """Worst elementwise |a - n| / max(|a|, |n|, floor). See the module docstring."""
    scale = np.maximum(np.maximum(np.abs(analytic), np.abs(numeric)), floor)
    return float(np.max(np.abs(analytic - numeric) / scale))


def check_gradients(
    model: MLP,
    x: np.ndarray,
    y: np.ndarray,
    grads: dict[str, np.ndarray],
    samples_per_tensor: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Return the worst error for each parameter tensor."""
    rng = np.random.default_rng(seed)
    base_loss, _ = _loss_and_pattern(model, x, y)
    floor = SCALE_FLOOR * max(1.0, abs(base_loss))
    errors = {}
    for name, param in model.params.items():
        indices = None
        if samples_per_tensor is not None:
            # Half the samples are the largest gradients, so that a mostly-zero
            # tensor (blank pixels, inactive units) is still really tested.
            half = samples_per_tensor // 2
            flat = np.concatenate([
                np.argsort(np.abs(grads[name]), axis=None)[-half:],
                rng.choice(param.size, size=min(half, param.size), replace=False),
            ])
            indices = [tuple(int(i) for i in np.unravel_index(f, param.shape)) for f in np.unique(flat)]
        numeric = numerical_gradient(model, x, y, name, indices)
        analytic = np.array([grads[name][index] for index in numeric])
        errors[name] = relative_error(analytic, np.array(list(numeric.values())), floor)
    return errors
