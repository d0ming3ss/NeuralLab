"""The contract between the trainer and a numerical backend.

The trainer drives training only through `Backend`. It never sees a model, an
optimizer or a framework, so every backend (NumPy now, PyTorch later) is used
by the same trainer code.

Results:
- `StepResult.loss` is the MEAN loss of the batch; metrics weight it by `size`.
- `EvalResult.loss_sum` is the SUM over the batch, so evaluation batches
  combine exactly.

State:
- `BackendState` is an immutable snapshot. Its arrays are read-only copies and
  its metadata is a frozen copy, so it shares no memory with the backend or
  with whoever built it. Array names are "model.W1", "model.b1", ... and
  "optimizer.<state>.<param>", e.g. "optimizer.m.W1". Parameter names and the
  NumPy (in, out) weight layout are the canonical form for every backend.

Usage rules every backend enforces:
- `eval_batch` only inside `eval_mode()`; `train_step` and `load_state_dict`
  never inside it. `eval_mode()` is not reentrant.
- A failed update (non-finite parameters or optimizer state, or an interrupted
  optimizer step) is not rolled back. The backend then refuses `train_step`,
  `eval_mode` and `state_dict` until a valid state is loaded, so corrupted
  state can be neither evaluated nor checkpointed.
"""

import dataclasses
import math
from collections.abc import Mapping
from contextlib import AbstractContextManager
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

from nnlab.training.errors import NonFiniteError, TrainingError

_MAX_DEPTH: Final = 16


class BatchError(TrainingError, ValueError):
    """An input batch has the wrong type, shape, dtype or values."""


class BackendStateError(TrainingError, ValueError):
    """A backend state is malformed or does not fit the backend it is loaded into."""


class BackendUsageError(TrainingError, RuntimeError):
    """A backend method was called in the wrong mode, or after a failed update."""


# --- results --------------------------------------------------------------


def _count(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _loss(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, got {type(value).__name__} {value!r}")
    try:
        value = float(value)
    except OverflowError:
        raise NonFiniteError(f"{name} is too large for a float64") from None
    if not math.isfinite(value):
        raise NonFiniteError(f"{name} is {value}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _normalize_result(result: Any, loss_field: str) -> None:
    """Validate a frozen result and store plain Python float and ints."""
    loss = _loss(getattr(result, loss_field), loss_field)
    size = _count(result.size, "size", minimum=1)
    correct = _count(result.correct, "correct", minimum=0)
    if correct > size:
        raise ValueError(f"correct ({correct}) exceeds size ({size})")
    for key, value in ((loss_field, loss), ("correct", correct), ("size", size)):
        object.__setattr__(result, key, value)


@dataclasses.dataclass(frozen=True)
class StepResult:
    """One training batch: mean loss, number of correct predictions, batch size."""

    loss: float
    correct: int
    size: int

    def __post_init__(self) -> None:
        _normalize_result(self, "loss")


@dataclasses.dataclass(frozen=True)
class EvalResult:
    """One evaluation batch: summed loss, number of correct predictions, batch size."""

    loss_sum: float
    correct: int
    size: int

    def __post_init__(self) -> None:
        _normalize_result(self, "loss_sum")


# --- state ----------------------------------------------------------------


def _frozen_json(value: Any, name: str, depth: int = 0) -> Any:
    """An immutable copy of JSON-like data: mappings become read-only, lists become tuples."""
    if depth > _MAX_DEPTH:
        raise BackendStateError(f"{name} is nested more than {_MAX_DEPTH} levels deep")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        value = float(value)
        if not math.isfinite(value):
            raise BackendStateError(f"{name} must be finite, got {value}")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise BackendStateError(f"{name} has a non-string key {key!r}")
            result[key] = _frozen_json(item, f"{name}.{key}", depth + 1)
        return MappingProxyType(result)
    if isinstance(value, (list, tuple)):
        return tuple(_frozen_json(item, f"{name}[{i}]", depth + 1) for i, item in enumerate(value))
    raise BackendStateError(f"{name} holds a {type(value).__name__}, which is not JSON data")


def _frozen_array(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise BackendStateError(f"{name} must be a numpy array, got {type(value).__name__}")
    if value.dtype.kind not in "biuf":
        raise BackendStateError(f"{name} must be numeric, got dtype {value.dtype}")
    copy = np.array(value, copy=True, order="C")
    copy.flags.writeable = False
    return copy


@dataclasses.dataclass(frozen=True, eq=False)
class BackendState:
    """Everything a backend needs to continue training exactly.

    `arrays`: model parameters and optimizer state arrays (see the module notes).
    `meta`: JSON data such as the model spec, optimizer settings and step counter.
    Both are copied on construction and cannot be modified afterwards.
    """

    arrays: Mapping[str, np.ndarray]
    meta: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.arrays, Mapping):
            raise BackendStateError(f"arrays must be a mapping, got {type(self.arrays).__name__}")
        if not isinstance(self.meta, Mapping):
            raise BackendStateError(f"meta must be a mapping, got {type(self.meta).__name__}")
        arrays = {}
        for key, value in self.arrays.items():
            if not isinstance(key, str):
                raise BackendStateError(f"array names must be strings, got {key!r}")
            arrays[key] = _frozen_array(value, f"arrays[{key!r}]")
        object.__setattr__(self, "arrays", MappingProxyType(arrays))
        object.__setattr__(self, "meta", _frozen_json(self.meta, "meta"))


# --- protocol -------------------------------------------------------------


@runtime_checkable
class Backend(Protocol):
    """What the trainer requires of a backend. See the module notes for the usage rules."""

    name: str

    @property
    def learning_rate(self) -> float: ...

    def describe(self) -> Mapping[str, Any]:
        """JSON data: layer sizes, dtype, parameter count, optimizer, versions."""
        ...

    def train_step(self, x: np.ndarray, y: np.ndarray) -> StepResult:
        """One optimizer update on a batch. Raises NonFiniteError instead of skipping it."""
        ...

    def eval_mode(self) -> AbstractContextManager[None]:
        """Context in which `eval_batch` may run and nothing may change the trained state."""
        ...

    def eval_batch(self, x: np.ndarray, y: np.ndarray) -> EvalResult:
        """Loss sum and correct count of a batch, without changing any state."""
        ...

    def state_dict(self) -> BackendState:
        """A snapshot that shares no memory with the backend."""
        ...

    def load_state_dict(self, state: BackendState) -> None:
        """Validate `state` completely, then copy it in. On any error nothing changes."""
        ...
