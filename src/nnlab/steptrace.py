"""Command line: record and verify training-step traces (Phase 4A).

    PYTHONPATH=src python -m nnlab.steptrace record --run experiments/runs/<run_id> \
        [--source latest|best|init] [--steps K] [--data-dir DIR] [--out DIR] [--quiet]
    PYTHONPATH=src python -m nnlab.steptrace verify BUNDLE [--run RUN_DIR] [--data-dir DIR]

`record` re-executes K (1-32) optimizer steps of the run's NumPy backend from
the source checkpoint (`init`: from the run's initial weights), with the batches
the run's seeds give, and writes `<out>/<trace_id>/` (default
`<run>/step_traces/`). Before anything is written the trace must pass every
check: the float64 checks of `nnlab.learning.verify`, the bit-exact checks and a
replay with a fresh backend. This is a short CPU computation (D38); nothing is
trained in the run, and no checkpoint or event log is touched.

`verify` reads a bundle and runs the float64 checks; with `--run` also the
bit-exact checks and the replay.

Exit codes: 0 success, 1 internal error, 2 usage, 3 rejected (run, data or
bundle), 5 the trace failed verification (nothing written).
"""

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Final, TextIO

EXIT_OK: Final = 0
EXIT_INTERNAL: Final = 1
EXIT_USAGE: Final = 2
EXIT_REJECTED: Final = 3
EXIT_FAILED: Final = 5

THREAD_VARIABLES: Final = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
DEFAULT_THREADS: Final = "4"  # as nnlab.train: the same BLAS threading as training


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise _UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m nnlab.steptrace", allow_abbrev=False,
                     description="Record or verify training-step traces.",
                     epilog="exit codes: 0 success, 1 internal error, 2 usage, 3 rejected, "
                            "5 failed verification")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    record = commands.add_parser("record", allow_abbrev=False,
                                 help="record K optimizer steps of a run")
    record.add_argument("--run", required=True, metavar="RUN_DIR", help="a training run directory")
    record.add_argument("--source", choices=("latest", "best", "init"), default="latest",
                        help="start from this checkpoint, or from the initial weights "
                             "(default: latest)")
    record.add_argument("--steps", type=int, default=1, metavar="K", help="1 to 32 (default 1)")
    record.add_argument("--data-dir", metavar="DIR",
                        help="directory with the MNIST files (default: data/mnist/raw)")
    record.add_argument("--out", metavar="DIR",
                        help="where to write the trace (default: RUN_DIR/step_traces)")
    record.add_argument("--quiet", action="store_true", help="print only the trace location")
    verify = commands.add_parser("verify", allow_abbrev=False, help="verify a step-trace bundle")
    verify.add_argument("bundle", metavar="BUNDLE")
    verify.add_argument("--run", metavar="RUN_DIR", help="also replay the steps from this run")
    verify.add_argument("--data-dir", metavar="DIR")
    for command in (record, verify):
        command.add_argument("--traceback", action="store_true",
                             help="print full tracebacks for internal errors (may contain paths)")
    return parser


def _shown(text: object) -> str:
    from nnlab.training.events import redact_paths

    return redact_paths(str(text))


def main(argv: list[str] | None = None, *, out: TextIO | None = None,
         err: TextIO | None = None) -> int:
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    try:
        args = build_parser().parse_args(argv)
    except _UsageError as error:
        print(f"error: {error} (see --help)", file=err)
        return EXIT_USAGE
    except SystemExit as exit_:  # --help
        return int(exit_.code or 0)
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, DEFAULT_THREADS)
    try:
        if args.command == "record":
            return _record(args, out, err)
        return _verify(args, out, err)
    except Exception as error:
        print(f"error: internal error: {type(error).__name__}: {_shown(error)}", file=err)
        if args.traceback:
            traceback.print_exc(file=err)
        return EXIT_INTERNAL


def _all_checks(trace, run, data_dir):
    from nnlab.backends.numpy_steptrace import exact_checks, replay_checks
    from nnlab.inference.verify import Verification
    from nnlab.learning import verify_step_trace

    checks = list(verify_step_trace(trace).checks)
    if run is not None:
        checks += exact_checks(trace) + replay_checks(trace, run, data_dir)
    return Verification(tuple(checks))


def _report(verification, out: TextIO) -> None:
    say = lambda text="": print(text, file=out)  # noqa: E731
    ran = [c for c in verification.checks if c.passed is not None]
    say(f"checks     {sum(c.passed for c in ran)} of {len(ran)} passed"
        + (f", {len(verification.unchecked)} not checked" if verification.unchecked else ""))
    worst: dict[str, float] = {}
    for check in ran:
        if check.max_error is not None and check.bound:
            kind = check.stage.split(".", 1)[1].split(".")[0]
            worst[kind] = max(worst.get(kind, 0.0), check.max_error / check.bound)
    if worst:
        say("           worst error / bound: "
            + ", ".join(f"{kind} {ratio:.2g}" for kind, ratio in worst.items()))
    for check in verification.unchecked:
        say(f"           not checked: {check.stage} ({check.note})")
    for check in verification.failures:
        detail = "" if check.max_error is None else f" error {check.max_error:.3g} > {check.bound:.3g}"
        say(f"FAILED     {check.stage}{detail} {check.note}".rstrip())


def _record(args, out: TextIO, err: TextIO) -> int:
    from nnlab.backends.numpy_steptrace import RecordingError, record_step_trace
    from nnlab.data import DataError
    from nnlab.learning import StepTraceError, write_step_trace
    from nnlab.learning.bundle import TRACE_DIR
    from nnlab.training.errors import CheckpointError, TrainingError

    run = Path(args.run)
    if not run.is_dir():
        print(f"error: run directory {_shown(run)!r} does not exist", file=err)
        return EXIT_USAGE
    try:
        trace = record_step_trace(run, source=args.source, steps=args.steps,
                                  data_dir=args.data_dir)
    except RecordingError as error:
        print(f"error: recording failed: {_shown(error)}", file=err)
        return EXIT_FAILED
    except (StepTraceError, CheckpointError, DataError, TrainingError) as error:
        print(f"error: rejected: {_shown(error)}", file=err)
        return EXIT_REJECTED
    verification = _all_checks(trace, run, args.data_dir)
    if not verification.passed or verification.unchecked:
        _report(verification, err)
        print("error: the trace did not pass every check; nothing was written", file=err)
        return EXIT_FAILED
    target = write_step_trace(trace, Path(args.out) if args.out else run / TRACE_DIR)
    if args.quiet:
        print(_shown(target), file=out)
        return EXIT_OK
    say = lambda text="": print(text, file=out)  # noqa: E731
    first, last = trace.steps[0], trace.steps[-1]
    source = trace.source
    origin = "initial weights" if source["kind"] == "init" else \
        f"{source['checkpoint']} (after epoch {source['epochs_completed']}, step {source['step']})"
    say(f"run        {trace.run_id}")
    say(f"source     {origin}")
    say(f"steps      {len(trace.steps)}: global step {first.global_step}"
        + (f"-{last.global_step}" if len(trace.steps) > 1 else "")
        + f", epoch {first.epoch} batch {first.batch}"
        + ("" if len(trace.steps) == 1 else f" to epoch {last.epoch} batch {last.batch}"))
    say(f"in run     {'yes: the run performed these steps' if trace.in_run else 'no: a continuation the run never trained'}")
    for step in trace.steps[:8]:
        say(f"           step {step.global_step}: loss {step.loss:.5g} -> {step.loss_after:.5g} "
            f"on the same {step.size} samples")
    if len(trace.steps) > 8:
        say(f"           ... {len(trace.steps) - 8} more")
    _report(verification, out)
    say(f"written    {_shown(target)} ({trace.size_bytes / 1e6:.1f} MB of tensors)")
    return EXIT_OK


def _verify(args, out: TextIO, err: TextIO) -> int:
    from nnlab.data import DataError
    from nnlab.learning import StepTraceError, read_step_trace
    from nnlab.training.errors import CheckpointError, TrainingError

    try:
        trace = read_step_trace(args.bundle)
    except StepTraceError as error:
        print(f"error: invalid bundle: {_shown(error)}", file=err)
        return EXIT_REJECTED
    try:
        verification = _all_checks(trace, Path(args.run) if args.run else None, args.data_dir)
    except (StepTraceError, CheckpointError, DataError, TrainingError) as error:
        print(f"error: rejected: {_shown(error)}", file=err)
        return EXIT_REJECTED
    print(f"trace      {trace.trace_id} ({len(trace.steps)} steps of run {trace.run_id})", file=out)
    _report(verification, out)
    return EXIT_OK if verification.passed else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
