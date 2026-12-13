"""python -m nnlab.export RUN_DIR [--kind best|last] [--data-dir DIR] [--out DIR]

Exports a run's model for the app (see nnlab.export) and checks parity on the whole
validation split. Prints the export directory. Exit 0 ok, 1 export or parity
failure, 2 usage error, 3 data unavailable.
"""

import argparse
import sys
from pathlib import Path
from typing import TextIO


def main(argv: list[str] | None = None, *, out: TextIO = sys.stdout,
         err: TextIO = sys.stderr) -> int:
    parser = argparse.ArgumentParser(prog="python -m nnlab.export", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--kind", choices=("best", "last"), default="best")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    from nnlab.data import DataError
    from nnlab.export.build import export_run
    from nnlab.export.manifest import ExportError, read_export
    from nnlab.inference import InferenceError, ModelError
    from nnlab.training.errors import TrainingError

    progress = (lambda _: None) if args.quiet else (lambda line: print(line, file=out, flush=True))
    try:
        directory = export_run(args.run, kind=args.kind, data_dir=args.data_dir, out=args.out,
                               progress=progress)
        manifest, _ = read_export(directory)
    except DataError as error:
        print(f"error: data unavailable: {error}", file=err)
        return 3
    except (ExportError, ModelError, InferenceError, TrainingError, OSError) as error:
        print(f"error: {error}", file=err)
        return 1
    parity = manifest["parity"]
    if not args.quiet:
        print(f"parity     {parity['samples']} {parity['split']} samples, "
              f"{parity['verify_failures']} verification failures, "
              f"predictions agree {parity['prediction_agreement']}/{parity['samples']}, "
              f"max |logit diff| {parity['max_abs_logit_diff_vs_reference']}", file=out)
    print(directory, file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
