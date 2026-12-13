"""Command line: run one inference with the NumPy reference engine and write its trace.

    PYTHONPATH=src python -m nnlab.infer --run experiments/runs/<run_id> \
        [--checkpoint best|latest] [--split val|train|test] [--index N] [--data-dir DIR] [--out DIR] [--quiet]

The model comes from the run's checkpoint; the input is sample N of a split,
regenerated deterministically from the configuration stored in the checkpoint
and checked against the model's dataset fingerprint. The trace bundle is written
to `<out>/<trace_id>/` (default `<run>/traces/`). Nothing is trained, downloaded
or modified besides the new bundle. Importing this module does nothing.

Exit codes: 0 success, 1 internal error, 2 usage, 3 input rejected, 4 model rejected.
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
EXIT_INPUT: Final = 3
EXIT_MODEL: Final = 4

THREAD_VARIABLES: Final = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise _UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m nnlab.infer",
        description="Run one inference with the NumPy reference engine and write its trace.",
        epilog="exit codes: 0 success, 1 internal error, 2 usage, 3 input rejected, "
               "4 model rejected",
        allow_abbrev=False,
    )
    parser.add_argument("--run", required=True, metavar="RUN_DIR", help="a training run directory")
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="best",
                        help="which checkpoint to load (default: best)")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val",
                        help="split to take the input sample from (default: val)")
    parser.add_argument("--index", type=int, default=0, help="sample index in the split")
    parser.add_argument("--data-dir", metavar="DIR",
                        help="directory with the MNIST files (default: data/mnist/raw)")
    parser.add_argument("--out", metavar="DIR", help="where to write the trace (default: RUN_DIR/traces)")
    parser.add_argument("--quiet", action="store_true", help="print only the trace location")
    parser.add_argument("--traceback", action="store_true",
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
        os.environ.setdefault(name, "4")
    try:
        return _main(args, out, err)
    except Exception as error:
        print(f"error: internal error: {type(error).__name__}: {_shown(error)}", file=err)
        if args.traceback:
            traceback.print_exc(file=err)
        return EXIT_INTERNAL


def _main(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:

    from nnlab.backends.numpy_reference import ReferenceEngine
    from nnlab.inference import (
        InferenceSession,
        InputError,
        ModelError,
        dataset_input,
        load_model,
        write_trace,
    )
    from nnlab.training.errors import CheckpointError, TrainingError

    run = Path(args.run)
    if not run.is_dir():
        print(f"error: run directory {_shown(run)!r} does not exist", file=err)
        return EXIT_USAGE
    try:
        model = load_model(run, kind=args.checkpoint)
    except (CheckpointError, ModelError, TrainingError) as error:
        print(f"error: model rejected: {_shown(error)}", file=err)
        return EXIT_MODEL
    try:
        given = dataset_input(model.source_config, args.split, args.index, data_dir=args.data_dir,
                              expected_fingerprint=model.provenance["dataset_fingerprint"])
    except (InputError, TrainingError) as error:
        print(f"error: input rejected: {_shown(error)}", file=err)
        return EXIT_INPUT

    sample = given.sample
    trace = InferenceSession(ReferenceEngine(model), preprocessing=given.preprocessing,
                             retain=0).run(sample)
    target = write_trace(trace, Path(args.out) if args.out else run / "traces")
    if args.quiet:
        print(_shown(target), file=out)
        return EXIT_OK

    say = lambda text="": print(text, file=out)  # noqa: E731
    say(f"model      {model.model_id}")
    say(f"           layers {list(model.layer_sizes)} {model.dtype.name}, "
        f"{model.num_parameters} parameters, run {model.provenance['run_id']} "
        f"{args.checkpoint} (epoch {model.provenance['epoch']})")
    say(f"backend    {trace.backend['name']} ({trace.backend['device_evidence']['detail']})")
    say(f"input      {args.split}[{args.index}]  label {sample.label}")
    say("stages")
    for stage in trace.stages:
        for tensor_id in stage.outputs:
            record = trace.tensors[tensor_id]
            summary = record.summary or {}
            stats = (f"min {summary['min']:.4g}  max {summary['max']:.4g}  "
                     f"positive {summary['positive']}") if "min" in summary else ""
            say(f"  {stage.id:<13} {tensor_id:<14} {str(record.shape):<10} {record.availability:<9} {stats}")
    probabilities = trace.values("probabilities")[0]
    ranking = trace.values("ranking")[0]
    say("logits     " + "  ".join(f"{v:.4g}" for v in trace.values(trace.output["logits"])[0]))
    say("ranking    " + "  ".join(f"{c}: {probabilities[c]:.4f}" for c in ranking))
    correct = "" if sample.label is None else (
        "  (correct)" if trace.predicted_class == sample.label else "  (wrong)")
    say(f"prediction {trace.predicted_class}{correct}")
    say(f"timing     model pass {trace.timing['model_pass_ns'] / 1e3:.1f} µs")
    say(f"trace      {_shown(target)}  ({trace.nbytes} bytes of tensor data)")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
