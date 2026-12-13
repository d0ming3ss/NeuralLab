"""The backend-agnostic training loop: epochs, validation, model selection, events.

The trainer talks to the model only through the `Backend` protocol and never
imports a backend, a model or an optimizer. `fit()` receives the train and
validation splits and a `DatasetSummary` (fingerprint and sizes only), so it
has no way to reach the test split. The trainer decides WHEN to checkpoint; a
`CheckpointWriter` (module `checkpoint`) decides how. Without a writer nothing
is written to disk, except by a given sink.

Lifecycle of one session (event types in brackets):

    new run:  [run_started]
              if validate_before_training: validate at epoch 0 [validation_completed]
                  (informational: never passed to model selection)
    resume:   check the checkpoint against config, dataset and backend (nothing
              changes on failure), restore backend, selector, history and
              counters [run_resumed]; no epoch-0 validation
    for epoch in (last completed + 1)..epochs:
        snapshot = backend.state_dict()          # before any batch (Correction A)
        [epoch_started]
        for each batch, in the order of shuffle stream (seed, epoch):
            STOP CHECK (boundary 1, between batches)
            backend.train_step -> [batch_completed] every log_every_n_batches and on the last batch
        [epoch_completed]                         # running training metrics
        if epoch % validate_every == 0 or epoch == epochs:
            validate [validation_completed]; update model selection
        checkpoints, if a writer is given and config.checkpoint enables them:
            "best" first if this epoch improved [checkpoint_saved], then "latest"
            [checkpoint_saved]. Both hold the complete state at this boundary.
        if early stopping triggers: [early_stopping_triggered] [training_completed: early_stopped]
        STOP CHECK (boundary 2, after a complete epoch, unless it was the last)
    [training_completed: completed]

How a session ends (exactly one terminal event, unless the event log itself fails):

- Cooperative stop at boundary 1 (`StopToken.request()`): the partial epoch's
  metrics are discarded, the backend is restored with `load_state_dict(snapshot)`
  and the restore is verified bit for bit against a fresh `state_dict()`. Then
  [training_interrupted abort=false] with epoch/step = the last COMPLETED epoch
  and its step count, and `fit` returns status "interrupted", rolled_back=True.
- Cooperative stop at boundary 2: the epoch is complete, nothing is rolled
  back; [training_interrupted abort=false] and status "interrupted".
- KeyboardInterrupt anywhere (possibly inside an optimizer step): the state
  may be half-updated, so NO rollback is attempted or claimed and no snapshot
  is requested. [training_interrupted abort=true] with the epoch in progress and
  the steps completed so far, then the KeyboardInterrupt is re-raised.
- Any other exception (non-finite values, invalid backend results, malformed
  batches, validation errors, failed rollback, a failed checkpoint write): the
  backend may be blocked, so it is not asked for state again and nothing more
  is saved. [training_failed] and `TrainingFailed` is raised from the original
  error. A failed checkpoint write leaves the previous file of that kind intact.
- If an event sink fails, no further event is attempted (that log may end in a
  partial record) and the failure is raised as `TrainingFailed`. If recording a
  terminal event fails, the original error is kept and the second error is
  attached to it as a note.

Checkpoints exist only at completed epoch boundaries (D3): a stop inside an
epoch rolls back and saves nothing, so `latest` stays at the last completed
epoch. "best" is written before "latest", so after a crash between the two the
best epoch is never newer than the resumable `latest` without its own file.
`last_checkpoint_epoch` in events is the last epoch saved as any kind (null if
none, including resumed sessions before their first save: then it is the
checkpoint's epoch).

Resuming (`resume_from`): the sequencer must continue the run's event log
(session >= 2) and the checkpoint must pass `checkpoint.check_resume`. The
shuffle order of an epoch depends only on (seed, epoch), so the resumed run
continues exactly where the uninterrupted one would. Bit-identical
continuation is only to be expected in the same environment: differences are
listed in `FitResult.resume` and raised as an `EnvironmentChangedWarning`.
`total_duration_s` counts the current session only.

Sinks are owned by the caller, which also closes them.
"""

import dataclasses
import re
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Literal

from nnlab.data.batching import evaluation_batches, training_batches
from nnlab.data.dataset import Split
from nnlab.training.backend import Backend, BackendState, EvalResult, StepResult
from nnlab.training.checkpoint import (
    Checkpoint,
    CheckpointWriter,
    EnvironmentChangedWarning,
    Progress,
    ResumeReport,
    check_resume,
    encode_checkpoint,
)
from nnlab.training.config import RunConfig
from nnlab.training.early_stopping import ModelSelector
from nnlab.training.environment import describe_environment
from nnlab.training.errors import TrainingError
from nnlab.training.events import (
    TERMINAL_TYPES,
    EventSequencer,
    EventSink,
    EventType,
    redact_paths,
)
from nnlab.training.metrics import BatchMetrics, EpochMetrics, EvalMetrics, MetricAccumulator
from nnlab.training.seeding import RandomStreams

_FINGERPRINT: Final = re.compile(r"sha256:[0-9a-f]{64}")
_MAX_MESSAGE: Final = 2000


class TrainingFailed(TrainingError):
    """A run failed. The original error is the `__cause__`."""

    def __init__(self, message: str, *, phase: str, epoch: int, step: int) -> None:
        super().__init__(message)
        self.phase = phase
        self.epoch = epoch
        self.step = step


class StopToken:
    """A thread-safe request to stop at the next safe boundary. Never installs signal handlers."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def request(self) -> None:
        self._event.set()

    @property
    def requested(self) -> bool:
        return self._event.is_set()


@dataclasses.dataclass(frozen=True)
class DatasetSummary:
    """What `run_started` records about the dataset: its fingerprint and split sizes. No data."""

    fingerprint: str
    train: int
    val: int
    test: int

    def __post_init__(self) -> None:
        if not isinstance(self.fingerprint, str) or not _FINGERPRINT.fullmatch(self.fingerprint):
            raise TrainingError("fingerprint must be 'sha256:' and 64 hex digits")
        for name in ("train", "val", "test"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise TrainingError(f"{name} size must be an integer >= 1, got {value!r}")

    @classmethod
    def from_dataset(cls, dataset: Any) -> "DatasetSummary":
        """Summarize an `nnlab.data.Dataset` outside `fit()`; only sizes are read from its splits."""
        return cls(dataset.fingerprint, len(dataset.train), len(dataset.val), len(dataset.test))


@dataclasses.dataclass(frozen=True)
class EpochRecord:
    """One completed epoch. `val` is None for epochs that were not validated."""

    epoch: int
    train: EpochMetrics
    val: EvalMetrics | None
    improved: bool
    best_epoch: int | None


@dataclasses.dataclass(frozen=True)
class FitResult:
    """How a session ended. Failures raise `TrainingFailed` instead.

    `interrupted_epoch` is the epoch whose partial progress was discarded (None
    if the run was not interrupted mid-epoch); `rolled_back` says whether the
    backend was restored to that epoch's start and verified.
    """

    status: Literal["completed", "early_stopped", "interrupted"]
    epochs_completed: int
    best_epoch: int | None
    best_value: float | None
    baseline: EvalMetrics | None
    history: tuple[EpochRecord, ...]
    steps: int
    samples_seen: int
    total_duration_s: float
    interrupted_epoch: int | None = None
    rolled_back: bool = False
    last_checkpoint_epoch: int | None = None
    resume: ResumeReport | None = None


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _same_state(a: BackendState, b: BackendState) -> bool:
    """Bit-for-bit equality of two backend states."""
    if set(a.arrays) != set(b.arrays) or _plain(a.meta) != _plain(b.meta):
        return False
    for name, x in a.arrays.items():
        y = b.arrays[name]
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            return False
    return True


class Trainer:
    """Runs one training session (`fit` may be called once)."""

    def __init__(
        self,
        config: RunConfig,
        backend: Backend,
        *,
        sequencer: EventSequencer,
        sinks: Sequence[EventSink] = (),
        stop: StopToken | None = None,
        clock: Callable[[], float] = time.perf_counter,
        checkpoints: CheckpointWriter | None = None,
        resume_from: Checkpoint | None = None,
    ) -> None:
        if not isinstance(config, RunConfig):
            raise TypeError(f"config must be a RunConfig, got {type(config).__name__}")
        if not isinstance(backend, Backend):
            raise TypeError(f"backend does not implement the Backend protocol: {type(backend).__name__}")
        if not isinstance(sequencer, EventSequencer):
            raise TypeError(f"sequencer must be an EventSequencer, got {type(sequencer).__name__}")
        if checkpoints is not None and not isinstance(checkpoints, CheckpointWriter):
            raise TypeError(f"checkpoints must be a CheckpointWriter, got {type(checkpoints).__name__}")
        if resume_from is not None and not isinstance(resume_from, Checkpoint):
            raise TypeError(f"resume_from must be a Checkpoint, got {type(resume_from).__name__}")
        if resume_from is None and sequencer.session != 1:
            raise TrainingError("a later session must resume from a checkpoint (resume_from)")
        if resume_from is not None and sequencer.session == 1:
            raise TrainingError("resuming needs a sequencer continuing the run's event log "
                                "(session >= 2)")
        self._config = config
        self._backend = backend
        self._sequencer = sequencer
        self._sinks = tuple(sinks)
        self._stop = StopToken() if stop is None else stop
        self._clock = clock
        self._checkpoints = checkpoints
        self._resume_from = resume_from
        self._resume: ResumeReport | None = None
        self._streams = RandomStreams.from_config(config)
        self._selector = ModelSelector.from_config(config.early_stopping)
        self._used = False
        # Progress, reported in events and errors.
        self._phase: Literal["train", "validate", "checkpoint"] = "validate"
        self._epoch = 0  # the epoch in progress (0 = before training)
        self._completed = 0  # the last completed epoch
        self._step = 0
        self._samples_seen = 0
        self._last_checkpoint_epoch: int | None = None
        self._baseline: EvalMetrics | None = None
        self._history: list[EpochRecord] = []
        self._events_broken = False
        self._terminal_emitted = False

    # --- events -------------------------------------------------------------

    def _emit(self, kind: EventType, data: Mapping[str, Any]) -> None:
        if self._events_broken:
            raise TrainingError("the event log failed earlier; no further events are recorded")
        event = self._sequencer.create(kind, data)  # validates; on error nothing is recorded
        try:
            for sink in self._sinks:
                sink.write(event)
        except BaseException:
            self._events_broken = True
            raise
        if kind in TERMINAL_TYPES:
            self._terminal_emitted = True

    def _emit_terminal(self, kind: EventType, data: Mapping[str, Any], error: BaseException) -> None:
        """Record a terminal event if that is still safe; a failure becomes a note on `error`."""
        if self._events_broken or self._terminal_emitted:
            return
        try:
            self._emit(kind, data)
        except BaseException as second:  # noqa: BLE001 - the original error must survive
            error.add_note(
                f"recording the {kind} event also failed: "
                f"{type(second).__name__}: {redact_paths(str(second))}"
            )

    # --- fit ----------------------------------------------------------------

    def fit(self, train: Split, val: Split, dataset: DatasetSummary) -> FitResult:
        if self._used:
            raise TrainingError("fit() may be called only once per Trainer")
        self._used = True
        self._check_inputs(train, val, dataset)

        start = self._clock()
        # Before the opening event is recorded no session exists, so errors propagate unchanged.
        if self._resume_from is None:
            self._emit(EventType.RUN_STARTED, self._run_started_payload(dataset))
        else:
            self._restore(self._resume_from, dataset)
            self._emit(EventType.RUN_RESUMED, {
                "from_epoch": self._completed, "checkpoint": self._resume_from.relative_path,
            })
        try:
            return self._run(train, val, start, dataset)
        except KeyboardInterrupt as interrupt:
            self._emit_terminal(EventType.TRAINING_INTERRUPTED, {
                "epoch": self._epoch, "step": self._step,
                "last_checkpoint_epoch": self._last_checkpoint_epoch, "abort": True,
            }, interrupt)
            raise
        except Exception as error:
            failure = TrainingFailed(
                f"training failed during {self._phase} at epoch {self._epoch}, step {self._step}: "
                f"{type(error).__name__}: {error}",
                phase=self._phase, epoch=self._epoch, step=self._step,
            )
            quantity = getattr(error, "quantity", None)
            names = getattr(error, "names", ())
            self._emit_terminal(EventType.TRAINING_FAILED, {
                "error_type": type(error).__name__,
                "message": redact_paths(str(error))[:_MAX_MESSAGE],
                "phase": self._phase,
                "quantity": quantity if isinstance(quantity, str) and quantity else None,
                "names": [n for n in names if isinstance(n, str) and n],
                "epoch": self._epoch,
                "step": self._step,
                "last_checkpoint_epoch": self._last_checkpoint_epoch,
            }, failure)
            raise failure from error

    def _check_inputs(self, train: Any, val: Any, dataset: Any) -> None:
        for name, split in (("train", train), ("val", val)):
            if not isinstance(split, Split):
                raise TypeError(f"{name} must be a Split, got {type(split).__name__}")
        if not isinstance(dataset, DatasetSummary):
            raise TypeError(f"dataset must be a DatasetSummary, got {type(dataset).__name__}")
        if (len(train), len(val)) != (dataset.train, dataset.val):
            raise TrainingError("the train and val splits do not match the dataset summary")
        features = self._config.model.layer_sizes[0]
        for name, split in (("train", train), ("val", val)):
            if split.X.shape[1] != features:
                raise TrainingError(f"{name} has {split.X.shape[1]} features, the model expects {features}")

    def _run_started_payload(self, dataset: DatasetSummary) -> dict[str, Any]:
        config = self._config.to_dict()
        # The only free-form path in the configuration; event payloads must not hold user paths.
        config["checkpoint"]["root_dir"] = redact_paths(config["checkpoint"]["root_dir"])
        return {
            "config": config,
            "seeds": self._streams.describe(),
            "environment": describe_environment(),
            "dataset": {
                "fingerprint": dataset.fingerprint,
                "sizes": {"train": dataset.train, "val": dataset.val, "test": dataset.test},
            },
            "backend": self._backend.describe(),
        }

    def _result(self, status: str, start: float, baseline, history, **extra: Any) -> FitResult:
        return FitResult(
            status=status, epochs_completed=self._completed,
            best_epoch=self._selector.best_epoch, best_value=self._selector.best_value,
            baseline=baseline, history=tuple(history), steps=self._step,
            samples_seen=self._samples_seen, total_duration_s=self._clock() - start,
            last_checkpoint_epoch=self._last_checkpoint_epoch, resume=self._resume, **extra,
        )

    # --- checkpoints ----------------------------------------------------------

    def _restore(self, checkpoint: Checkpoint, dataset: DatasetSummary) -> None:
        """Validate everything, then restore backend, selector, history and counters.

        Nothing is changed before every check has passed. `load_state_dict`
        itself validates before copying in, and the result is verified bit for bit.
        """
        report = check_resume(
            checkpoint, config=self._config, run_id=self._sequencer.run_id,
            dataset_fingerprint=dataset.fingerprint,
            dataset_sizes={"train": dataset.train, "val": dataset.val, "test": dataset.test},
            backend=self._backend,
        )
        selector = ModelSelector.from_config(self._config.early_stopping)
        selector.load_state_dict(checkpoint.selector)
        history = [EpochRecord(**entry) for entry in checkpoint.history]

        self._backend.load_state_dict(checkpoint.state)
        if not _same_state(self._backend.state_dict(), checkpoint.state):
            raise TrainingError("the backend state could not be verified after loading the checkpoint")
        self._selector = selector
        self._history = history
        self._baseline = checkpoint.baseline
        self._completed = self._epoch = checkpoint.epochs_completed
        self._step, self._samples_seen = checkpoint.step, checkpoint.samples_seen
        self._last_checkpoint_epoch = checkpoint.epochs_completed
        self._resume = report
        if report.environment_differences:
            warnings.warn(EnvironmentChangedWarning(
                "resuming in a different environment; the continuation is not expected to be "
                "bit-identical: " + "; ".join(report.environment_differences)
            ), stacklevel=3)

    def _save_checkpoints(self, epoch: int, decision: Any, dataset: DatasetSummary,
                          history: list[EpochRecord], baseline: EvalMetrics | None) -> None:
        """Save "best" (if improved), then "latest", at the boundary after `epoch`."""
        settings = self._config.checkpoint
        if self._checkpoints is None or not settings.enabled:
            return
        improved = decision is not None and decision.improved
        kinds = [kind for kind, wanted in (("best", settings.save_best and improved),
                                           ("latest", settings.save_latest)) if wanted]
        if not kinds:
            return
        phase, self._phase = self._phase, "checkpoint"
        if decision is not None and decision.should_stop:
            status = "early_stopped"
        elif epoch == self._config.training.epochs:
            status = "completed"
        else:
            status = "running"
        progress = Progress(
            status=status, epochs_completed=epoch, step=self._step,
            samples_seen=self._samples_seen, baseline=baseline, history=tuple(history),
            selector=self._selector.state_dict(),
        )
        state = self._backend.state_dict()
        created = self._checkpoints.clock()
        description = self._backend.describe()
        for kind in kinds:
            started = self._clock()
            data = encode_checkpoint(
                kind=kind, run_id=self._sequencer.run_id, config=self._config,
                dataset_fingerprint=dataset.fingerprint,
                dataset_sizes={"train": dataset.train, "val": dataset.val, "test": dataset.test},
                backend_description=description, state=state, progress=progress, created=created,
            )
            saved = self._checkpoints.write(kind, data)
            self._last_checkpoint_epoch = epoch
            self._emit(EventType.CHECKPOINT_SAVED, {
                "kind": kind, "epoch": epoch, "path": saved.relative_path,
                "bytes": saved.report.bytes, "duration_s": self._clock() - started,
            })
        self._phase = phase

    # --- the loop -------------------------------------------------------------

    def _run(self, train: Split, val: Split, start: float, dataset: DatasetSummary) -> FitResult:
        settings = self._config.training
        baseline = self._baseline
        history = list(self._history)

        if self._resume_from is None and settings.validate_before_training:
            baseline = self._validate(val, epoch=0)
            self._emit(EventType.VALIDATION_COMPLETED, {
                **dataclasses.asdict(baseline),
                "improved": False, "best_epoch": None, "best_value": None, "bad_rounds": 0,
            })

        for epoch in range(self._completed + 1, settings.epochs + 1):
            self._epoch = epoch
            self._phase = "train"
            # Correction A: the recovery point, before any batch of this epoch can run.
            snapshot = self._backend.state_dict()
            boundary = (self._step, self._samples_seen)

            train_metrics = self._train_epoch(train, epoch)
            if train_metrics is None:  # stop requested between batches
                self._rollback(snapshot)
                self._step, self._samples_seen = boundary
                self._emit(EventType.TRAINING_INTERRUPTED, {
                    "epoch": self._completed, "step": self._step,
                    "last_checkpoint_epoch": self._last_checkpoint_epoch, "abort": False,
                })
                return self._result("interrupted", start, baseline, history,
                                    interrupted_epoch=epoch, rolled_back=True)
            self._emit(EventType.EPOCH_COMPLETED, dataclasses.asdict(train_metrics))

            val_metrics = decision = None
            if epoch % settings.validate_every == 0 or epoch == settings.epochs:
                val_metrics = self._validate(val, epoch=epoch)
                value = val_metrics.loss if self._selector.monitor == "val_loss" else val_metrics.accuracy
                decision = self._selector.update(value, epoch)
                self._emit(EventType.VALIDATION_COMPLETED, {
                    **dataclasses.asdict(val_metrics),
                    "improved": decision.improved, "best_epoch": decision.best_epoch,
                    "best_value": decision.best_value, "bad_rounds": decision.bad_rounds,
                })
            self._completed = epoch
            history.append(EpochRecord(
                epoch=epoch, train=train_metrics, val=val_metrics,
                improved=decision is not None and decision.improved,
                best_epoch=self._selector.best_epoch,
            ))
            self._save_checkpoints(epoch, decision, dataset, history, baseline)

            if decision is not None and decision.should_stop:
                self._emit(EventType.EARLY_STOPPING_TRIGGERED, {
                    "epoch": epoch, "best_epoch": decision.best_epoch,
                    "best_value": decision.best_value, "patience": self._selector.patience,
                })
                result = self._result("early_stopped", start, baseline, history)
                self._emit_completed(result)
                return result
            if self._stop.requested and epoch < settings.epochs:
                self._emit(EventType.TRAINING_INTERRUPTED, {
                    "epoch": self._completed, "step": self._step,
                    "last_checkpoint_epoch": self._last_checkpoint_epoch, "abort": False,
                })
                return self._result("interrupted", start, baseline, history)

        result = self._result("completed", start, baseline, history)
        self._emit_completed(result)
        return result

    def _emit_completed(self, result: FitResult) -> None:
        self._emit(EventType.TRAINING_COMPLETED, {
            "status": result.status, "epochs_completed": result.epochs_completed,
            "best_epoch": result.best_epoch, "best_value": result.best_value,
            "total_duration_s": result.total_duration_s,
        })

    # --- training -----------------------------------------------------------

    def _train_epoch(self, train: Split, epoch: int) -> EpochMetrics | None:
        """Train one epoch; None if a stop was requested before it completed."""
        settings = self._config.training
        batches = training_batches(
            train, settings.batch_size, epoch=epoch, streams=self._streams,
            shuffle=settings.shuffle, drop_last=settings.drop_last,
        )
        size = len(train)
        if settings.drop_last:
            num_batches = size // settings.batch_size
        else:
            num_batches = -(-size // settings.batch_size)
        self._emit(EventType.EPOCH_STARTED, {"epoch": epoch, "num_batches": num_batches})

        totals = MetricAccumulator()
        started = self._clock()
        learning_rate = self._backend.learning_rate
        for index, (x, y) in enumerate(batches, start=1):
            if self._stop.requested:
                return None
            result = self._backend.train_step(x, y)
            if not isinstance(result, StepResult):
                raise TrainingError(f"train_step returned {type(result).__name__}, not StepResult")
            if result.size != len(y):
                raise TrainingError(f"train_step reported {result.size} samples for a batch of {len(y)}")
            metrics = BatchMetrics(loss=result.loss, correct=result.correct, size=result.size)
            totals.add(metrics)
            self._step += 1
            self._samples_seen += metrics.size
            learning_rate = self._backend.learning_rate
            if index % settings.log_every_n_batches == 0 or index == num_batches:
                self._emit(EventType.BATCH_COMPLETED, {
                    "epoch": epoch, "batch": index, "step": self._step, "size": metrics.size,
                    "loss": metrics.loss, "correct": metrics.correct, "accuracy": metrics.accuracy,
                    "learning_rate": learning_rate, "samples_seen": self._samples_seen,
                })
        if totals.batches != num_batches:
            raise TrainingError(f"epoch {epoch} produced {totals.batches} batches, expected {num_batches}")
        return EpochMetrics.from_aggregate(
            totals.snapshot(), epoch=epoch, duration_s=self._clock() - started,
            learning_rate=learning_rate,
        )

    def _rollback(self, snapshot: BackendState) -> None:
        """Restore the epoch-start state and verify it. Only used after a cooperative stop."""
        self._backend.load_state_dict(snapshot)
        if not _same_state(self._backend.state_dict(), snapshot):
            raise TrainingError("the backend state could not be verified after the rollback")

    # --- validation ---------------------------------------------------------

    def _validate(self, val: Split, *, epoch: int) -> EvalMetrics:
        """One pass over the validation split in stored order. Never trains."""
        self._phase = "validate"
        totals = MetricAccumulator()
        started = self._clock()
        with self._backend.eval_mode():
            for x, y in evaluation_batches(val, self._config.training.eval_batch_size):
                result = self._backend.eval_batch(x, y)
                if not isinstance(result, EvalResult):
                    raise TrainingError(f"eval_batch returned {type(result).__name__}, not EvalResult")
                if result.size != len(y):
                    raise TrainingError(f"eval_batch reported {result.size} samples for a batch of {len(y)}")
                totals.add_sum(loss_sum=result.loss_sum, correct=result.correct, size=result.size)
        return EvalMetrics.from_aggregate(
            totals.snapshot(), split="val", epoch=epoch, duration_s=self._clock() - started
        )


__all__ = [
    "DatasetSummary", "EpochRecord", "FitResult", "StopToken", "Trainer", "TrainingFailed",
]
