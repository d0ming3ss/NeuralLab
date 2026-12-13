"""Validation samples for the app, stored next to an export (Phase 3A).

    python -m nnlab.export.samples EXPORT_DIR [--data-dir DIR]

The app classifies real validation samples without reading the dataset files or
re-deriving the split. An export directory may hold:

    samples.u8 / samples.f4   the raw inputs of the validation split, in split order,
                              C order, little-endian (uint8 images for MNIST)
    samples.json              canonical JSON: format SAMPLES_FORMAT, version 1, split,
                              count, shape (per sample), dtype, sha256 of the data
                              file, labels, source_rows, dataset_fingerprint, model_id

New exports get these files from `export_run`. For an existing export this command
rebuilds the split from the run (`<export>/../..`) and checks that the run's model
is the exported one. The files are written atomically and never replaced. The test
split is never written.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Final, TextIO

import numpy as np

from nnlab.export.manifest import ExportError, canonical

SAMPLES_FORMAT: Final = "nnlab-export-samples"
SAMPLES_JSON: Final = "samples.json"
DATA_FILES: Final = {"uint8": "samples.u8", "float32": "samples.f4"}


def write_samples(directory: Path, *, raw: np.ndarray, labels: np.ndarray, rows: np.ndarray,
                  dataset_fingerprint: str, model_id: str) -> dict[str, Any]:
    """Write samples.json and the data file into `directory`; returns the description."""
    dtype = raw.dtype.name
    if dtype not in DATA_FILES:
        raise ExportError(f"samples of dtype {dtype} cannot be stored")
    if not (len(raw) == len(labels) == len(rows)) or len(raw) == 0:
        raise ExportError("samples, labels and rows must have the same non-zero length")
    data = np.ascontiguousarray(raw.astype(raw.dtype.newbyteorder("<"), copy=False)).tobytes()
    data_file = DATA_FILES[dtype]
    description = {
        "format": SAMPLES_FORMAT, "version": 1, "split": "val", "count": int(len(raw)),
        "shape": [int(d) for d in raw.shape[1:]], "dtype": dtype, "file": data_file,
        "sha256": hashlib.sha256(data).hexdigest(),
        "labels": [int(v) for v in labels], "source_rows": [int(v) for v in rows],
        "dataset_fingerprint": dataset_fingerprint, "model_id": model_id,
    }
    for name in (SAMPLES_JSON, data_file):
        if (directory / name).exists():
            raise ExportError(f"{name} already exists in the export")
    for name, payload in ((data_file, data), (SAMPLES_JSON, canonical(description))):
        fd, temp = tempfile.mkstemp(prefix=f".{name}.", dir=directory)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            os.chmod(temp, 0o644)
            os.link(temp, directory / name)  # fails instead of replacing
        finally:
            os.unlink(temp)
    return description


def read_samples(directory: Path) -> tuple[dict[str, Any], np.ndarray]:
    """samples.json and the inputs, checked (canonical form, size, SHA-256)."""
    header = (directory / SAMPLES_JSON).read_bytes()
    description = json.loads(header)
    if description.get("format") != SAMPLES_FORMAT or description.get("version") != 1 \
            or canonical(description) != header:
        raise ExportError("samples.json is not a canonical samples description of version 1")
    data = (directory / description["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != description["sha256"]:
        raise ExportError("the samples file does not match its SHA-256")
    dtype = np.dtype(description["dtype"]).newbyteorder("<")
    shape = (description["count"], *description["shape"])
    if len(data) != int(np.prod(shape)) * dtype.itemsize:
        raise ExportError("the samples file has the wrong size")
    return description, np.frombuffer(data, dtype=dtype).reshape(shape)


def main(argv: list[str] | None = None, *, out: TextIO = sys.stdout,
         err: TextIO = sys.stderr) -> int:
    parser = argparse.ArgumentParser(prog="python -m nnlab.export.samples", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    from nnlab.data import DataError
    from nnlab.export.build import validation_inputs
    from nnlab.export.manifest import read_export
    from nnlab.inference import ModelError, load_model
    from nnlab.training.errors import TrainingError

    try:
        manifest, _ = read_export(args.export)
        model = load_model(args.export.resolve().parent.parent)
        if model.model_id != manifest["model"]["model_id"]:
            raise ExportError("the run's best checkpoint is not the exported model")
        raw, labels, _, _, rows, fingerprint = validation_inputs(model, args.data_dir,
                                                                 with_rows=True)
        description = write_samples(args.export, raw=raw, labels=labels, rows=rows,
                                    dataset_fingerprint=fingerprint, model_id=model.model_id)
    except DataError as error:
        print(f"error: data unavailable: {error}", file=err)
        return 3
    except (ExportError, ModelError, TrainingError, OSError) as error:
        print(f"error: {error}", file=err)
        return 1
    print(f"samples    {description['count']} {description['split']} samples written", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
