"""Model selection on validation results, and optional early stopping.

Selection is always on; stopping is on only when `patience` is set (D6).

- The first validated value always counts as an improvement.
- mode "min" (val_loss):     improved if value < best - min_delta
  mode "max" (val_accuracy): improved if value > best + min_delta
  `min_delta` is absolute. A tie is not an improvement, so the earliest best
  epoch is kept, and "best" changes only on an improved epoch.
- Patience counts VALIDATION ROUNDS without improvement; training should stop
  once `bad_rounds >= patience`. With validate_every=1 that equals epochs.
- Only training epochs (>= 1) are accepted: the epoch-0 baseline is
  informational and never reaches the selector (D12).

The selector knows nothing about models, backends or checkpoints.
"""

import dataclasses
import math
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any, Final, Literal

from nnlab.training.config import MONITORS, EarlyStoppingConfig
from nnlab.training.errors import NonFiniteError, TrainingError

MODES: Final = {"val_loss": "min", "val_accuracy": "max"}


class SelectionError(TrainingError, ValueError):
    """Invalid selector settings, an out-of-order epoch, or a malformed selector state."""


def _epoch(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise SelectionError(f"epoch must be an integer >= 1, got {value!r}")
    return int(value)


def _value(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SelectionError(f"monitored value must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise NonFiniteError(f"monitored validation value is {value}")
    return value


@dataclasses.dataclass(frozen=True)
class Decision:
    """The outcome of one validation round."""

    improved: bool
    should_stop: bool
    best_epoch: int
    best_value: float
    bad_rounds: int


class ModelSelector:
    def __init__(
        self,
        monitor: Literal["val_loss", "val_accuracy"] = "val_loss",
        mode: Literal["min", "max"] | None = None,
        patience: int | None = None,
        min_delta: float = 0.0,
    ) -> None:
        if monitor not in MONITORS:
            raise SelectionError(f"monitor must be one of {list(MONITORS)}, got {monitor!r}")
        expected = MODES[monitor]
        if mode is None:
            mode = expected
        if mode != expected:
            raise SelectionError(f"{monitor} is selected with mode {expected!r}, got {mode!r}")
        if patience is not None and (
            isinstance(patience, bool) or not isinstance(patience, Integral) or patience < 1
        ):
            raise SelectionError(f"patience must be None or an integer >= 1, got {patience!r}")
        if isinstance(min_delta, bool) or not isinstance(min_delta, Real) or not (
            math.isfinite(min_delta) and min_delta >= 0
        ):
            raise SelectionError(f"min_delta must be a finite number >= 0, got {min_delta!r}")
        self.monitor = monitor
        self.mode = mode
        self.patience = None if patience is None else int(patience)
        self.min_delta = float(min_delta)
        self.best_epoch: int | None = None
        self.best_value: float | None = None
        self.bad_rounds = 0
        self.last_epoch: int | None = None

    @classmethod
    def from_config(cls, config: EarlyStoppingConfig) -> "ModelSelector":
        return cls(config.monitor, config.mode, config.patience, config.min_delta)

    @property
    def enabled(self) -> bool:
        """Whether early stopping (not selection) is active."""
        return self.patience is not None

    def _improves(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def update(self, value: float, epoch: int) -> Decision:
        """Record the monitored value of a validated training epoch. Invalid input changes nothing."""
        epoch = _epoch(epoch)
        value = _value(value)
        if self.last_epoch is not None and epoch <= self.last_epoch:
            raise SelectionError(f"epoch {epoch} is not after the last validated epoch {self.last_epoch}")
        improved = self._improves(value)
        if improved:
            self.best_epoch, self.best_value, self.bad_rounds = epoch, value, 0
        else:
            self.bad_rounds += 1
        self.last_epoch = epoch
        return Decision(
            improved=improved,
            should_stop=self.enabled and self.bad_rounds >= self.patience,
            best_epoch=self.best_epoch,
            best_value=self.best_value,
            bad_rounds=self.bad_rounds,
        )

    # --- state, for checkpoints (Stage 6) -----------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "monitor": self.monitor, "mode": self.mode, "patience": self.patience,
            "min_delta": self.min_delta, "best_epoch": self.best_epoch,
            "best_value": self.best_value, "bad_rounds": self.bad_rounds,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate completely, then restore. Settings must match this selector's."""
        if not isinstance(state, Mapping) or set(state) != set(self.state_dict()):
            raise SelectionError(f"selector state must have exactly the keys {sorted(self.state_dict())}")
        for key in ("monitor", "mode", "patience", "min_delta"):
            if state[key] != getattr(self, key) or type(state[key]) is bool:
                raise SelectionError(f"selector state has {key}={state[key]!r}, expected {getattr(self, key)!r}")
        best_epoch, best_value, last_epoch = state["best_epoch"], state["best_value"], state["last_epoch"]
        bad_rounds = state["bad_rounds"]
        if isinstance(bad_rounds, bool) or not isinstance(bad_rounds, Integral) or bad_rounds < 0:
            raise SelectionError(f"bad_rounds must be an integer >= 0, got {bad_rounds!r}")
        if last_epoch is None:
            if best_epoch is not None or best_value is not None or bad_rounds:
                raise SelectionError("a selector without validated epochs cannot have a best value")
        else:
            last_epoch, best_epoch, best_value = _epoch(last_epoch), _epoch(best_epoch), _value(best_value)
            if best_epoch > last_epoch:
                raise SelectionError(f"best_epoch {best_epoch} is after last_epoch {last_epoch}")
        self.best_epoch, self.best_value = best_epoch, best_value
        self.bad_rounds, self.last_epoch = int(bad_rounds), last_epoch
