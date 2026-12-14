"""Training-step trace bundles on disk.

    <directory>/<trace_id>/
        step_trace.json   canonical JSON (sorted keys, no whitespace, ASCII)
        tensors.bin       every tensor, each starting at a multiple of 64 bytes,
                          little-endian, C order; padding is zero

step_trace.json holds every trace field; each step lists its tensors with
`availability`, `how`, `shape`, `dtype`, `summary` (min, max, mean, l2 in
float64), `storage` {"offset", "nbytes"} and `sha256`. Like inference bundles
(2B), it is written to a hidden temporary directory, fsynced and renamed into
place; an existing bundle is never overwritten. Reading is strict: exact keys,
format and version, alignment, bounds, no overlap, hashes, summaries, the tensor
set of the contract, finite numbers, no user-specific paths.
"""

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Final

import numpy as np

from nnlab.learning.trace import (
    TRACE_FORMAT,
    TRACE_VERSION,
    Step,
    StepTensor,
    StepTrace,
    StepTraceError,
    summarize,
    tensor_kind,
)
from nnlab.training.events import redact_paths

TRACE_FILE: Final = "step_trace.json"
TENSOR_FILE: Final = "tensors.bin"
ALIGNMENT: Final = 64
MAX_JSON_BYTES: Final = 16 * 2**20
MAX_BLOB_BYTES: Final = 256 * 2**20
TRACE_DIR: Final = "step_traces"

_TOP_KEYS: Final = frozenset({"format", "version", "trace_id", "created", "run_id", "source",
                              "model", "optimizer", "training", "dataset", "environment",
                              "environment_differences", "in_run", "steps", "blob_bytes"})
_STEP_KEYS: Final = frozenset({"index", "epoch", "batch", "global_step", "rows", "source_rows",
                               "loss", "loss_after", "optimizer_t", "tensors"})
_TENSOR_KEYS: Final = frozenset({"availability", "how", "shape", "dtype", "summary", "storage",
                                 "sha256"})


def _canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _no_private_paths(value: Any, name: str) -> None:
    if isinstance(value, str):
        if redact_paths(value) != value:
            raise StepTraceError(f"{name} contains a user-specific or absolute path")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _no_private_paths(key, f"a key of {name}")
            _no_private_paths(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _no_private_paths(item, f"{name}[{i}]")


def _little(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False)).tobytes()


def encode_step_trace(trace: StepTrace) -> tuple[bytes, bytes]:
    """(step_trace.json bytes, tensors.bin bytes)."""
    if not isinstance(trace, StepTrace):
        raise TypeError(f"expected a StepTrace, got {type(trace).__name__}")
    blob = bytearray()
    steps = []
    for step in trace.steps:
        tensors = {}
        for name in sorted(step.tensors):
            data = step.array(name)
            blob.extend(b"\0" * (-len(blob) % ALIGNMENT))
            raw = _little(data)
            availability, how = tensor_kind(name)
            tensors[name] = {
                "availability": availability, "how": how, "shape": list(data.shape),
                "dtype": data.dtype.name, "summary": summarize(data),
                "storage": {"offset": len(blob), "nbytes": len(raw)},
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            blob.extend(raw)
        steps.append({
            "index": step.index, "epoch": step.epoch, "batch": step.batch,
            "global_step": step.global_step, "rows": list(step.rows),
            "source_rows": list(step.source_rows), "loss": step.loss,
            "loss_after": step.loss_after,
            "optimizer_t": None if step.optimizer_t is None else list(step.optimizer_t),
            "tensors": tensors,
        })
    header = {
        "format": TRACE_FORMAT, "version": TRACE_VERSION, "trace_id": trace.trace_id,
        "created": trace.created, "run_id": trace.run_id, "source": trace.source,
        "model": trace.model, "optimizer": trace.optimizer, "training": trace.training,
        "dataset": trace.dataset, "environment": trace.environment,
        "environment_differences": list(trace.environment_differences),
        "in_run": trace.in_run, "steps": steps, "blob_bytes": len(blob),
    }
    _no_private_paths(header, "step trace")
    if len(blob) > MAX_BLOB_BYTES:
        raise StepTraceError(f"the trace needs {len(blob)} bytes, more than {MAX_BLOB_BYTES}")
    return _canonical(header), bytes(blob)


def write_step_trace(trace: StepTrace, directory: str | PathLike[str]) -> Path:
    """Write `<directory>/<trace_id>/` atomically and return its path."""
    header, blob = encode_step_trace(trace)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / trace.trace_id
    if target.exists():
        raise StepTraceError(f"a step trace {trace.trace_id} already exists")
    temporary = Path(tempfile.mkdtemp(prefix=f".{trace.trace_id}.tmp-", dir=directory))
    try:
        for name, data in ((TENSOR_FILE, blob), (TRACE_FILE, header)):
            with open(temporary / name, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
        os.rename(temporary, target)
    except BaseException:
        for name in (TENSOR_FILE, TRACE_FILE):
            (temporary / name).unlink(missing_ok=True)
        temporary.rmdir()
        raise
    try:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass  # directory sync is best effort; the rename itself is atomic
    return target


# --- reading ----------------------------------------------------------------------


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StepTraceError(f"duplicate key {key!r} in step_trace.json")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise StepTraceError(f"step_trace.json contains the non-standard number {name}")


def _exact(value: Any, keys: frozenset[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        got = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise StepTraceError(f"{name} must have exactly the keys {sorted(keys)}, got {got}")
    return value


def _read_array(name: str, entry: dict[str, Any], blob: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    storage, dtype, shape = entry["storage"], entry["dtype"], entry["shape"]
    if not isinstance(storage, dict) or set(storage) != {"offset", "nbytes"}:
        raise StepTraceError(f"tensor {name!r} needs storage {{offset, nbytes}}")
    offset, nbytes = storage["offset"], storage["nbytes"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (offset, nbytes)):
        raise StepTraceError(f"tensor {name!r}: offset and nbytes must be non-negative integers")
    if offset % ALIGNMENT:
        raise StepTraceError(f"tensor {name!r} is not {ALIGNMENT}-byte aligned")
    if offset + nbytes > len(blob):
        raise StepTraceError(f"tensor {name!r} extends beyond tensors.bin")
    if not isinstance(shape, list) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0
                                          for n in shape):
        raise StepTraceError(f"tensor {name!r}: invalid shape {shape!r}")
    if dtype not in ("float32", "float64", "int64"):
        raise StepTraceError(f"tensor {name!r}: invalid dtype {dtype!r}")
    np_dtype = np.dtype(dtype).newbyteorder("<")
    if int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize != nbytes:
        raise StepTraceError(f"tensor {name!r}: {nbytes} bytes do not fit {dtype} {shape}")
    raw = blob[offset:offset + nbytes]
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise StepTraceError(f"tensor {name!r}: SHA-256 mismatch")
    array = np.frombuffer(raw, dtype=np_dtype).reshape(shape).astype(np.dtype(dtype), copy=False)
    return array, (offset, offset + nbytes)


def decode_step_trace(header: bytes, blob: bytes) -> StepTrace:
    if len(header) > MAX_JSON_BYTES:
        raise StepTraceError("step_trace.json is too large")
    try:
        data = json.loads(header.decode("ascii"), object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StepTraceError(f"step_trace.json is not valid ASCII JSON: {error}") from None
    data = _exact(data, _TOP_KEYS, "step_trace.json")
    if data["format"] != TRACE_FORMAT or data["version"] != TRACE_VERSION:
        raise StepTraceError(f"not a {TRACE_FORMAT} v{TRACE_VERSION} bundle "
                             f"({data['format']!r} v{data['version']!r})")
    _no_private_paths(data, "step trace")
    if data["blob_bytes"] != len(blob):
        raise StepTraceError(f"tensors.bin has {len(blob)} bytes, step_trace.json says "
                             f"{data['blob_bytes']}")
    if not isinstance(data["steps"], list):
        raise StepTraceError("steps must be a list")
    spans: list[tuple[int, int]] = []
    steps = []
    for position, raw_step in enumerate(data["steps"], start=1):
        step = _exact(raw_step, _STEP_KEYS, f"step {position}")
        if not isinstance(step["tensors"], dict):
            raise StepTraceError(f"step {position}: tensors must be an object")
        tensors = {}
        for name, raw_entry in step["tensors"].items():
            entry = _exact(raw_entry, _TENSOR_KEYS, f"step {position} tensor {name!r}")
            availability, how = tensor_kind(name)
            if (entry["availability"], entry["how"]) != (availability, how):
                raise StepTraceError(f"step {position}: {name} must be {availability} ({how})")
            array, span = _read_array(name, entry, blob)
            if entry["summary"] != summarize(array):
                raise StepTraceError(f"step {position}: the summary of {name} does not match")
            spans.append(span)
            tensors[name] = StepTensor(name, array)
        t = step["optimizer_t"]
        if t is not None and (not isinstance(t, list) or len(t) != 2):
            raise StepTraceError(f"step {position}: optimizer_t must be null or [t, t + 1]")
        for key in ("rows", "source_rows"):
            values = step[key]
            if not isinstance(values, list) or any(
                    isinstance(v, bool) or not isinstance(v, int) for v in values):
                raise StepTraceError(f"step {position}: {key} must be a list of integers")
        steps.append(Step(
            index=step["index"], epoch=step["epoch"], batch=step["batch"],
            global_step=step["global_step"], rows=tuple(step["rows"]),
            source_rows=tuple(step["source_rows"]), loss=step["loss"],
            loss_after=step["loss_after"], optimizer_t=None if t is None else tuple(t),
            tensors=tensors,
        ))
    spans.sort()
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start < end:
            raise StepTraceError("two tensors overlap in tensors.bin")
    if not isinstance(data["environment_differences"], list):
        raise StepTraceError("environment_differences must be a list")
    return StepTrace(
        trace_id=data["trace_id"], created=data["created"], run_id=data["run_id"],
        source=data["source"], model=data["model"], optimizer=data["optimizer"],
        training=data["training"], dataset=data["dataset"], environment=data["environment"],
        environment_differences=tuple(data["environment_differences"]), in_run=data["in_run"],
        steps=tuple(steps),
    )


def read_step_trace(path: str | PathLike[str]) -> StepTrace:
    """Read and validate a step-trace bundle directory."""
    path = Path(path)
    try:
        with open(path / TRACE_FILE, "rb") as file:
            header = file.read(MAX_JSON_BYTES + 1)
        with open(path / TENSOR_FILE, "rb") as file:
            blob = file.read(MAX_BLOB_BYTES + 1)
    except OSError as error:
        raise StepTraceError(f"could not read step trace {path.name!r}: {error.strerror}") from None
    if len(blob) > MAX_BLOB_BYTES:
        raise StepTraceError("tensors.bin is too large")
    return decode_step_trace(header, blob)
