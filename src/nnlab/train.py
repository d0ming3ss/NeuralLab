"""Command-line entry point: one manually started training session.

    python -m nnlab.train --config CONFIG.json                    start a new run
    python -m nnlab.train --config CONFIG.json --resume RUN_DIR   continue a run

Importing this module trains nothing, imports no NumPy and changes nothing;
only `main()` does work, and only `python -m nnlab.train` calls it.

`main()` sets the BLAS thread variables (unless already set) BEFORE NumPy is
first imported, so they take effect; their values are recorded with the
environment. It never changes a configuration value: `--resume` needs the
configuration again, and resuming checks its trajectory hash.

Ctrl-C (SIGINT) or SIGTERM once: stop cooperatively at the next batch
boundary (the partial epoch is rolled back; the run stays resumable). Twice:
abort immediately (KeyboardInterrupt; the state may be half-updated, nothing
is saved).

Exit codes (EXIT_*): 0 completed or early-stopped, 1 internal error, 2 usage
error, 3 configuration error (or its MNIST files missing or not verified), 4 run or
resume rejected, 5 training failed,
6 interrupted (resumable), 130 aborted.

Output: a readable summary on stdout, errors and warnings on stderr, never an
absolute path. The machine-readable record is the run's events.jsonl.
"""

import argparse
import json
import os
import signal
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any, Final, TextIO

EXIT_OK: Final = 0
EXIT_INTERNAL: Final = 1
EXIT_USAGE: Final = 2
EXIT_CONFIG: Final = 3
EXIT_REJECTED: Final = 4
EXIT_FAILED: Final = 5
EXIT_INTERRUPTED: Final = 6
EXIT_ABORTED: Final = 130

THREAD_VARIABLES: Final = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
DEFAULT_THREADS: Final = "4"  # the value tests/conftest.py uses (docs/architecture.md)


def _set_thread_variables() -> None:
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, DEFAULT_THREADS)


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # raise instead of exiting, so main() returns a code
        raise _UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m nnlab.train",
        description="Train on synthetic data with the NumPy backend. Runs only when invoked.",
        epilog="exit codes: 0 completed/early-stopped, 1 internal error, 2 usage, "
               "3 configuration, 4 run/resume rejected, 5 training failed, "
               "6 interrupted (resumable), 130 aborted",
        allow_abbrev=False,
    )
    parser.add_argument("--config", required=True, metavar="FILE",
                        help="run configuration (strict JSON, see docs/training.md)")
    parser.add_argument("--resume", metavar="RUN_DIR",
                        help="continue this run directory from checkpoints/latest.npz")
    parser.add_argument("--recover-event-log", action="store_true",
                        help="with --resume: if events.jsonl ends in an unfinished record, keep "
                             "a copy of the file and drop that record (see docs/training.md)")
    parser.add_argument("--data-dir", metavar="DIR",
                        help="directory with the MNIST files (default: data/mnist/raw); "
                             "synthetic data ignores it")
    parser.add_argument("--quiet", action="store_true", help="no per-epoch progress lines")
    parser.add_argument("--traceback", action="store_true",
                        help="print full tracebacks for internal errors (may contain paths)")
    return parser


# --- output -------------------------------------------------------------------


class _Console:
    def __init__(self, out: TextIO, err: TextIO, quiet: bool = False) -> None:
        self.out, self.err, self.quiet = out, err, quiet

    def say(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def error(self, text: str) -> None:
        print(f"error: {text}", file=self.err, flush=True)

    def warn(self, text: str) -> None:
        print(f"warning: {text}", file=self.err, flush=True)


def _shown_path(text: str) -> str:
    from nnlab.training.events import redact_paths

    return redact_paths(str(text))


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)


class ProgressSink:
    """Readable progress lines from events (an event sink; never closes the stream)."""

    def __init__(self, console: _Console, epochs: int) -> None:
        self._console, self._epochs = console, epochs

    def write(self, event) -> None:
        d, kind, say = event.data, event.type, self._console.say
        if kind == "run_started":
            say(f"session {event.session} started")
        elif kind == "run_resumed":
            say(f"session {event.session} resumed after epoch {d['from_epoch']} ({d['checkpoint']})")
        elif kind == "validation_completed" and d["epoch"] == 0:
            say(f"epoch 0 baseline   val loss {_fmt(d['loss'])}  acc {_fmt(d['accuracy'])}")
        elif kind == "epoch_completed":
            say(f"epoch {d['epoch']}/{self._epochs}  train loss {_fmt(d['loss'])}  "
                f"acc {_fmt(d['accuracy'])}  ({_fmt(d['duration_s'])} s)")
        elif kind == "validation_completed":
            mark = "  * best" if d["improved"] else ""
            say(f"    val loss {_fmt(d['loss'])}  acc {_fmt(d['accuracy'])}  "
                f"best epoch {_fmt(d['best_epoch'])}{mark}")
        elif kind == "checkpoint_saved":
            say(f"    saved {d['path']} (epoch {d['epoch']}, {d['bytes']} bytes)")
        elif kind == "early_stopping_triggered":
            say(f"early stopping at epoch {d['epoch']} (best epoch {d['best_epoch']}, "
                f"patience {d['patience']})")

    def close(self) -> None:
        pass


def _show_warning(console: _Console):
    def show(message, category, filename, lineno, file=None, line=None):
        console.warn(f"{category.__name__}: {_shown_path(message)}")  # no file names
    return show


# --- signals -------------------------------------------------------------------


class _Signals:
    """First SIGINT/SIGTERM: cooperative stop. Second: KeyboardInterrupt (abort)."""

    def __init__(self, stop, console: _Console) -> None:
        self._stop, self._console = stop, console
        self._previous: dict[int, Any] = {}

    def _handle(self, signum, frame) -> None:
        if self._stop.requested:
            raise KeyboardInterrupt
        self._stop.request()
        self._console.warn(f"{signal.Signals(signum).name} received: stopping at the next batch "
                           "boundary; the partial epoch is rolled back. Send it again to abort.")

    def __enter__(self) -> "_Signals":
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc_info) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)


# --- helpers -----------------------------------------------------------------------


def _make_backend(config):
    """The backend for `config` (a seam for tests)."""
    from nnlab.backends import create_backend

    return create_backend(config)


def _describe(console: _Console, config, dataset, backend, environment) -> None:
    from nnlab.training.runs import _redacted_config

    data, _ = _redacted_config(config)
    console.say("configuration:")
    console.say(json.dumps(data, indent=2, sort_keys=True))
    console.say(f"config_hash      {config.config_hash()}")
    console.say(f"trajectory_hash  {config.trajectory_hash()}")
    console.say(f"dataset          {dataset.fingerprint}  train {len(dataset.train)}, "
                f"val {len(dataset.val)}, test {len(dataset.test)} (test is never used)")
    description = backend.describe()
    console.say(f"backend          {description.get('name')}  layers {description.get('layer_sizes')}  "
                f"{description.get('dtype')}  {description.get('num_parameters')} parameters")
    blas = environment["blas"]
    threads = ", ".join(f"{k}={v}" for k, v in environment["thread_variables"].items())
    console.say(f"environment      Python {environment['python']['version']}, NumPy "
                f"{environment['numpy']}, {environment['os']['system']} {environment['machine']}, "
                f"BLAS {' '.join(filter(None, (blas['name'] or 'unknown', blas['version'])))} "
                f"(build configuration); "
                f"{threads}")


def _run_location(config, run) -> str:
    root = config.checkpoint.root_dir
    shown = _shown_path(root)
    return f"{shown}/{run.run_id}" if shown == root else f"<checkpoint.root_dir>/{run.run_id}"


def _outcome(error: BaseException, failure=None) -> dict[str, Any]:
    from nnlab.training.runs import clean_message

    cause = error.__cause__ if failure is not None and error.__cause__ is not None else error
    return {
        "error_type": type(cause).__name__,
        "message": clean_message(str(cause)),
        "phase": getattr(failure, "phase", None),
        "epoch": getattr(failure, "epoch", None),
        "step": getattr(failure, "step", None),
    }


# --- main ------------------------------------------------------------------------------


def main(argv: list[str] | None = None, *, out: TextIO | None = None,
         err: TextIO | None = None) -> int:
    console = _Console(sys.stdout if out is None else out, sys.stderr if err is None else err)
    try:
        args = build_parser().parse_args(argv)
    except _UsageError as error:
        console.error(f"{error} (see --help)")
        return EXIT_USAGE
    except SystemExit as exit_:  # --help
        return int(exit_.code or 0)
    if args.recover_event_log and not args.resume:
        console.error("--recover-event-log needs --resume RUN_DIR")
        return EXIT_USAGE

    console.quiet = args.quiet
    _set_thread_variables()  # before anything imports NumPy
    try:
        return _main(args, console)
    except Exception as error:  # an internal error: report it, never as success
        console.error(f"internal error: {type(error).__name__}: {_shown_path(error)}")
        if args.traceback:
            traceback.print_exc(file=console.err)
        return EXIT_INTERNAL


def _main(args: argparse.Namespace, console: _Console) -> int:
    from nnlab.data import DataError, build_dataset
    from nnlab.training.backend import BackendStateError
    from nnlab.training.checkpoint import read_checkpoint
    from nnlab.training.config import load_config
    from nnlab.training.environment import describe_environment
    from nnlab.training.errors import CheckpointError, ConfigError, ResumeMismatchError
    from nnlab.training.events import EventError, EventSequencer, read_events
    from nnlab.training.runs import RunDirectory, RunError, inspect_event_log, recover_event_log
    from nnlab.training.seeding import RandomStreams

    try:
        config = load_config(args.config)
    except FileNotFoundError:
        console.error(f"configuration file not found: {_shown_path(args.config)}")
        return EXIT_CONFIG
    except OSError as error:
        console.error(f"could not read the configuration: {error.strerror}")
        return EXIT_CONFIG
    except ConfigError as error:
        console.error(f"invalid configuration: {_shown_path(error)}")
        return EXIT_CONFIG

    try:
        dataset = build_dataset(config.data, RandomStreams.from_config(config),
                                data_dir=args.data_dir)
    except DataError as error:
        console.error(f"data unavailable: {_shown_path(error)}")
        return EXIT_CONFIG
    backend = _make_backend(config)
    environment = describe_environment()
    _describe(console, config, dataset, backend, environment)

    if args.resume is None:
        try:
            run = RunDirectory.create(Path(config.checkpoint.root_dir), config=config,
                                      dataset=dataset, backend_description=backend.describe(),
                                      environment=environment)
        except RunError as error:
            console.error(str(error))
            return EXIT_REJECTED
        console.say(f"run              {run.run_id}")
        console.say(f"run directory    {_run_location(config, run)}")
        run.prepare_session(config=config, from_epoch=0)
        return _execute(console, run, config, backend, dataset,
                        sequencer=EventSequencer(run.run_id), checkpoint=None)

    # --- resume ---
    shown = _shown_path(args.resume)
    try:
        run = RunDirectory.open(Path(args.resume))
    except RunError as error:
        console.error(f"cannot resume {shown}: {error}")
        return EXIT_REJECTED
    try:
        recovery = None
        try:
            state = inspect_event_log(run.events_path)
        except (EventError, RunError) as error:
            console.error(f"cannot resume: events.jsonl is invalid and cannot be recovered "
                          f"safely: {error}")
            return EXIT_REJECTED
        if state.trailing != "none":
            if not args.recover_event_log:
                console.error(
                    f"cannot resume: events.jsonl ends in an unfinished record "
                    f"({state.trailing_bytes} bytes after the last complete event, seq "
                    f"{state.events[-1].seq}). Rerun with --recover-event-log to keep a copy of "
                    "the file and drop that record.")
                return EXIT_REJECTED
            recovery = recover_event_log(run.events_path)
            console.warn(f"event log recovered: dropped an unfinished last record of "
                         f"{recovery.discarded_bytes} bytes; the original is kept as "
                         f"{recovery.preserved_as}")
        elif args.recover_event_log:
            console.say("event log       intact, nothing to recover")
        events = read_events(run.events_path)

        if not run.checkpoint_path.is_file():
            console.error("cannot resume: the run has no checkpoints/latest.npz")
            return EXIT_REJECTED
        checkpoint = read_checkpoint(run.checkpoint_path)
        run.check_consistency(checkpoint, events)
        from nnlab.training.checkpoint import check_resume, stale_temporaries

        report = check_resume(
            checkpoint, config=config, run_id=run.run_id,
            dataset_fingerprint=dataset.fingerprint,
            dataset_sizes={"train": len(dataset.train), "val": len(dataset.val),
                           "test": len(dataset.test)},
            backend=backend, environment=environment,
        )
    except (RunError, EventError, CheckpointError, ResumeMismatchError, BackendStateError) as error:
        run.close()
        kind = "incompatible" if isinstance(error, ResumeMismatchError) else "invalid run"
        console.error(f"cannot resume ({kind}): {_shown_path(error)}")
        return EXIT_REJECTED
    except BaseException:
        run.close()
        raise

    console.say(f"run              {run.run_id} (resuming after epoch {report.from_epoch} "
                f"of {config.training.epochs}, from {report.checkpoint})")
    if report.changed_settings:
        console.say(f"changed settings {', '.join(report.changed_settings)} "
                    "(outside the trajectory hash)")
    for name in stale_temporaries(run.checkpoint_path.parent):
        console.warn(f"leftover temporary file checkpoints/{name} from an interrupted write "
                     "(not used, not deleted)")
    if report.environment_differences:
        console.warn("the environment differs from the one that wrote the checkpoint; resuming "
                     "is allowed, but the continuation is NOT expected to be bit-identical:")
        for line in report.environment_differences:
            console.warn(f"  {line}")
    else:
        console.say("environment      same as recorded in the checkpoint (bit-identical "
                    "continuation expected; BLAS compared by build configuration only)")
    try:
        for note in run.reconcile(events, checkpoint):
            console.warn(f"manifest: {note}")
    except RunError as error:
        run.close()
        console.error(f"cannot resume: {error}")
        return EXIT_REJECTED
    run.prepare_session(config=config, from_epoch=checkpoint.epochs_completed,
                        changed_settings=report.changed_settings,
                        environment_differences=report.environment_differences,
                        recovery=recovery)
    return _execute(console, run, config, backend, dataset,
                    sequencer=EventSequencer(run.run_id, previous=events[-1]),
                    checkpoint=checkpoint)


def _execute(console: _Console, run, config, backend, dataset, *, sequencer, checkpoint) -> int:
    """Run one session. Owns and closes every sink and the run lock, on every path.

    A sink that fails to close turns success into EXIT_FAILED: its file may be incomplete.
    """
    sinks: list[Any] = []
    closed = False
    try:
        code = _session(console, run, config, backend, dataset, sequencer, checkpoint, sinks)
    finally:
        closed = _close(console, sinks)
        run.close()
    if not closed and code in (EXIT_OK, EXIT_INTERRUPTED):
        code = EXIT_FAILED
    return code


def _close(console: _Console, sinks: list[Any]) -> bool:
    ok = True
    for sink in sinks:
        try:
            sink.close()
        except Exception as error:  # noqa: BLE001 - every sink is closed, every failure reported
            console.error(f"could not close {type(sink).__name__}: {_shown_path(error)}")
            ok = False
    return ok


def _session(console: _Console, run, config, backend, dataset, sequencer, checkpoint,
             sinks: list[Any]) -> int:
    from nnlab.training.backend import BackendStateError
    from nnlab.training.checkpoint import CheckpointWriter, EnvironmentChangedWarning
    from nnlab.training.early_stopping import SelectionError
    from nnlab.training.errors import CheckpointError, ResumeMismatchError, TrainingError
    from nnlab.training.events import JsonlFileSink
    from nnlab.training.runs import ManifestSink, RunError
    from nnlab.training.trainer import DatasetSummary, StopToken, Trainer, TrainingFailed

    sinks.append(JsonlFileSink(run.events_path))
    sinks.append(ManifestSink(run))
    if not console.quiet:
        sinks.append(ProgressSink(console, config.training.epochs))
    writer = CheckpointWriter(run.path) if config.checkpoint.enabled else None
    stop = StopToken()
    trainer = Trainer(config, backend, sequencer=sequencer, sinks=sinks, stop=stop,
                      checkpoints=writer, resume_from=checkpoint)
    with warnings.catch_warnings(), _Signals(stop, console):
        warnings.simplefilter("always", EnvironmentChangedWarning)
        warnings.showwarning = _show_warning(console)
        try:
            result = trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
        except TrainingFailed as failure:
            console.error(f"training failed during {failure.phase} at epoch {failure.epoch}, "
                          f"step {failure.step}: {_shown_path(failure.__cause__ or failure)}")
            code = EXIT_FAILED
            _end(console, run, "failed", None, outcome=_outcome(failure, failure))
            return code
        except KeyboardInterrupt as interrupt:
            console.error("aborted: the state may be half-updated; nothing was saved for the "
                          "epoch in progress")
            code = EXIT_ABORTED
            _end(console, run, "aborted", None, outcome=_outcome(interrupt))
            return code
        except (ResumeMismatchError, CheckpointError, BackendStateError, SelectionError,
                RunError) as error:
            # Raised before the session opened: the run is unchanged.
            console.error(f"cannot start the session: {_shown_path(error)}")
            code = EXIT_REJECTED
            return code
        except TrainingError as error:
            console.error(f"cannot start the session: {type(error).__name__}: "
                          f"{_shown_path(error)}")
            code = EXIT_FAILED
            if run.session_open:
                _end(console, run, "failed", None, outcome=_outcome(error))
            return code

    status = result.status
    code = EXIT_INTERRUPTED if status == "interrupted" else EXIT_OK
    if not _end(console, run, status, result.epochs_completed, result.best_epoch,
                result.best_value):
        code = EXIT_FAILED
    console.say(f"{status}: {result.epochs_completed}/{config.training.epochs} epochs, "
                f"best epoch {_fmt(result.best_epoch)} ({config.early_stopping.monitor} "
                f"{_fmt(result.best_value)}), last checkpoint epoch "
                f"{_fmt(result.last_checkpoint_epoch)}")
    if status == "interrupted":
        how = ("the partial epoch was rolled back" if result.rolled_back
               else "stopped at an epoch boundary")
        console.say(f"interrupted after epoch {result.epochs_completed} ({how}); resume with "
                    "--resume and the same --config")
    manifest_epoch = run.manifest["last_checkpoint_epoch"]
    if manifest_epoch != result.last_checkpoint_epoch and result.last_checkpoint_epoch is not None:
        console.error(f"the manifest records checkpoint epoch {manifest_epoch}, the trainer "
                      f"{result.last_checkpoint_epoch}")
        code = EXIT_FAILED
    return code


def _end(console: _Console, run, status: str, epochs_completed, best_epoch=None, best_value=None,
         outcome=None) -> bool:
    """Record how the session ended; report (never hide) a failure to do so."""
    from nnlab.training.runs import RunError

    if not run.session_open:
        return True
    try:
        run.end_session(status=status, epochs_completed=epochs_completed, best_epoch=best_epoch,
                        best_value=best_value, outcome=outcome)
        return True
    except RunError as error:
        console.error(f"the session ended as {status!r}, but the manifest could not record it: "
                      f"{error}")
        return False


if __name__ == "__main__":
    sys.exit(main())
