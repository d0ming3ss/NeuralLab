"""Test doubles for the trainer tests. Imported by module name (tests/training has no __init__.py).

`ScriptedBackend` implements the Backend protocol without any numerics: losses
and accuracies come from scripts, and a small state (a weight vector, a moment
vector and a step counter) changes deterministically with every step, so
rollback can be checked bit for bit. Every call is logged.
"""

import contextlib
import itertools
from datetime import datetime, timezone

import numpy as np

from nnlab.data import build_dataset
from nnlab.training.backend import (
    BackendState,
    BackendUsageError,
    EvalResult,
    StepResult,
)
from nnlab.training.config import RunConfig
from nnlab.training.errors import NonFiniteError
from nnlab.training.events import EventIOError, EventSequencer, MemorySink
from nnlab.training.seeding import RandomStreams
from nnlab.training.trainer import DatasetSummary, StopToken, Trainer


def make_config(*, early_stopping=None, optimizer="adam", seed=3, **training) -> RunConfig:
    settings = {"epochs": 3, "batch_size": 8, "eval_batch_size": 4}
    settings.update(training)
    data = {
        "schema_version": 1, "seed": seed, "data_seed": 11,
        "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4,
                 "num_classes": 3, "noise": 0.5, "separation": 3.0},
        "model": {"layer_sizes": [4, 8, 3]},
        "optimizer": {"name": optimizer, "learning_rate": 0.01},
        "training": settings,
    }
    if early_stopping is not None:
        data["early_stopping"] = early_stopping
    return RunConfig.from_dict(data)


def make_dataset(config: RunConfig):
    return build_dataset(config.data, RandomStreams.from_config(config))


def counting_clock(step: float = 1.0):
    """A deterministic monotonic clock advancing by `step` on every call."""
    counter = itertools.count()
    return lambda: next(counter) * step


def make_sequencer() -> EventSequencer:
    fixed = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
    return EventSequencer("test-run", clock=lambda: fixed, monotonic=counting_clock(0.5))


class ScriptedBackend:
    """See the module docstring.

    train_losses / val_losses: one value per train step / per validation round;
    the last value repeats. fail_at_step: raise NonFiniteError on that step and
    block like the NumPy backend. interrupt_at_step: half-apply the update, then
    raise KeyboardInterrupt.
    """

    name = "scripted"

    def __init__(self, *, train_losses=(0.5,), val_losses=(1.0,), val_correct=None,
                 fail_at_step=None, interrupt_at_step=None, eval_failure=None,
                 bad_result_at_step=None, corrupt_on_load=False):
        self.weights = np.zeros(3)
        self.moment = np.zeros(3)
        self.t = 0
        self.train_losses = list(train_losses)
        self.val_losses = list(val_losses)
        self.val_correct = val_correct
        self.fail_at_step = fail_at_step
        self.interrupt_at_step = interrupt_at_step
        self.eval_failure = eval_failure
        self.bad_result_at_step = bad_result_at_step
        self.corrupt_on_load = corrupt_on_load
        self.calls: list[str] = []
        self.snapshots: list[BackendState] = []
        self.seen_rows: set[bytes] = set()
        self.blocked = False
        self.in_eval = False
        self.val_round = 0

    @property
    def learning_rate(self) -> float:
        return 0.01

    def describe(self):
        return {"name": self.name, "layer_sizes": [4, 8, 3]}

    def _record_rows(self, x):
        self.seen_rows.update(row.tobytes() for row in x)

    def train_step(self, x, y):
        self.calls.append("train_step")
        assert not self.in_eval, "train_step inside eval_mode"
        if self.blocked:
            raise BackendUsageError("blocked")
        self._record_rows(x)
        step = self.t + 1
        if step == self.fail_at_step:
            self.weights += np.inf  # the update produced garbage
            self.blocked = True
            raise NonFiniteError("non-finite parameter: model.w")
        if step == self.interrupt_at_step:
            self.weights[0] += 1.0  # half applied
            raise KeyboardInterrupt
        self.t = step
        self.moment = 0.9 * self.moment + float(x.mean())
        self.weights = self.weights - 0.01 * self.moment
        if step == self.bad_result_at_step:
            return {"loss": 0.1}
        loss = self.train_losses[min(step - 1, len(self.train_losses) - 1)]
        return StepResult(loss=loss, correct=int(np.count_nonzero(y == 0)), size=len(y))

    @contextlib.contextmanager
    def eval_mode(self):
        self.calls.append("eval_mode")
        self.in_eval = True
        try:
            yield
        finally:
            self.in_eval = False
            self.val_round += 1

    def eval_batch(self, x, y):
        self.calls.append("eval_batch")
        assert self.in_eval
        self._record_rows(x)
        if self.eval_failure is not None and self.val_round == self.eval_failure:
            raise NonFiniteError("non-finite evaluation logits: logits")
        value = self.val_losses[min(self.val_round, len(self.val_losses) - 1)]
        correct = int(np.count_nonzero(y == 0)) if self.val_correct is None else min(
            len(y), self.val_correct[min(self.val_round, len(self.val_correct) - 1)])
        return EvalResult(loss_sum=value * len(y), correct=correct, size=len(y))

    def state_dict(self):
        self.calls.append("state_dict")
        if self.blocked:
            raise BackendUsageError("state_dict refused after a failed update")
        state = BackendState(arrays={"model.w": self.weights, "optimizer.m.w": self.moment},
                             meta={"t": self.t})
        self.snapshots.append(state)
        return state

    def load_state_dict(self, state):
        self.calls.append("load_state_dict")
        self.weights = np.array(state.arrays["model.w"])
        self.moment = np.array(state.arrays["optimizer.m.w"])
        self.t = state.meta["t"]
        if self.corrupt_on_load:
            self.weights[0] += 1.0
        self.blocked = False


class StopAt:
    """A sink that requests a stop when it sees an event matching `predicate`."""

    def __init__(self, stop: StopToken, predicate):
        self.stop, self.predicate = stop, predicate

    def write(self, event):
        if self.predicate(event):
            self.stop.request()

    def close(self):
        pass


class FailingSink:
    """A sink that raises EventIOError for events matching `predicate`."""

    def __init__(self, predicate):
        self.predicate = predicate
        self.written = []

    def write(self, event):
        if self.predicate(event):
            raise EventIOError("disk full")
        self.written.append(event)

    def close(self):
        pass


def run(config, backend, *, extra_sinks=(), stop=None, memory=None):
    """Fit once and return (result, events). Pass `memory` to inspect events after a raise."""
    dataset = make_dataset(config)
    memory = MemorySink() if memory is None else memory
    trainer = Trainer(config, backend, sequencer=make_sequencer(),
                      sinks=(memory, *extra_sinks), stop=stop, clock=counting_clock())
    result = trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
    return result, memory.events
