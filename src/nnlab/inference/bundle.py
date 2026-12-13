"""Trace bundles: an `InferenceTrace` on disk (D19).

    <directory>/<trace_id>/
        trace.json    canonical JSON (sorted keys, no whitespace, ASCII)
        tensors.bin   the data of every observed/derived tensor, each starting at a
                      multiple of 64 bytes, little-endian, C order; padding is zero

trace.json holds every trace field plus, per tensor, `storage`
({"offset", "nbytes"} or null) and `sha256` of its bytes (or null). The format
is meant to be memory-mapped: a reader maps tensors.bin and views each tensor in
place (Swift: `Data(contentsOf:options:.alwaysMapped)`; NumPy: `np.frombuffer`).

Writing creates a hidden temporary directory next to the target, writes and
fsyncs both files, then renames it into place; an existing bundle is never
overwritten. Reading is strict: exact keys, format and version, sizes, alignment,
bounds, no overlap, hashes, finite JSON numbers, no user-specific paths. Nothing
is ever unpickled.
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

from nnlab.inference.trace import (
    TRACE_FORMAT,
    TRACE_VERSION,
    WITH_DATA,
    InferenceTrace,
    Stage,
    TensorRecord,
    TraceError,
    thaw,
)
from nnlab.training.events import redact_paths

TRACE_FILE: Final = "trace.json"
TENSOR_FILE: Final = "tensors.bin"
ALIGNMENT: Final = 64
MAX_JSON_BYTES: Final = 16 * 2**20
MAX_BLOB_BYTES: Final = 2**31

_TOP_KEYS: Final = frozenset({"format", "version", "trace_id", "created", "mode", "complete",
                              "model", "backend", "input", "stages", "tensors",
                              "expected_tensors", "output", "timing", "blob_bytes"})
_TENSOR_KEYS: Final = frozenset({"role", "availability", "shape", "dtype", "reason",
                                 "parameter", "formula", "sources", "summary", "storage",
                                 "sha256"})
_STAGE_KEYS: Final = frozenset({"id", "kind", "layer", "inputs", "outputs", "duration_ns", "note"})


class BundleError(TraceError):
    """A trace bundle cannot be written or is invalid."""


def _canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _no_private_paths(value: Any, name: str) -> None:
    if isinstance(value, str):
        if redact_paths(value) != value:
            raise BundleError(f"{name} contains a user-specific or absolute path")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _no_private_paths(key, f"a key of {name}")
            _no_private_paths(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _no_private_paths(item, f"{name}[{i}]")


def _little(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False)).tobytes()


def encode_trace(trace: InferenceTrace) -> tuple[bytes, bytes]:
    """(trace.json bytes, tensors.bin bytes)."""
    if not isinstance(trace, InferenceTrace):
        raise TypeError(f"expected an InferenceTrace, got {type(trace).__name__}")
    blob = bytearray()
    tensors = {}
    for key in sorted(trace.tensors):
        record = trace.tensors[key]
        entry = {
            "role": record.role, "availability": record.availability,
            "shape": None if record.shape is None else list(record.shape),
            "dtype": record.dtype, "reason": record.reason, "parameter": record.parameter,
            "formula": record.formula, "sources": list(record.sources),
            "summary": thaw(record.summary), "storage": None, "sha256": None,
        }
        if record.data is not None:
            blob.extend(b"\0" * (-len(blob) % ALIGNMENT))
            data = _little(record.data)
            entry["storage"] = {"offset": len(blob), "nbytes": len(data)}
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            blob.extend(data)
        tensors[key] = entry
    header = {
        "format": TRACE_FORMAT, "version": TRACE_VERSION, "trace_id": trace.trace_id,
        "created": trace.created, "mode": trace.mode, "complete": trace.complete,
        "model": thaw(trace.model), "backend": thaw(trace.backend), "input": thaw(trace.input),
        "stages": [s.to_json() for s in trace.stages], "tensors": tensors,
        "expected_tensors": list(trace.expected_tensors), "output": thaw(trace.output),
        "timing": thaw(trace.timing), "blob_bytes": len(blob),
    }
    _no_private_paths(header, "trace")
    return _canonical(header), bytes(blob)


def write_trace(trace: InferenceTrace, directory: str | PathLike[str]) -> Path:
    """Write `<directory>/<trace_id>/` atomically and return its path."""
    header, blob = encode_trace(trace)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / trace.trace_id
    if target.exists():
        raise BundleError(f"a trace bundle {trace.trace_id} already exists")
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
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"duplicate key {key!r} in trace.json")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise BundleError(f"trace.json contains {name}, which is not valid JSON")


def _exact(value: Any, keys: frozenset[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        got = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise BundleError(f"{name} must have keys {sorted(keys)}, got {got}")
    return value


def decode_trace(header: bytes, blob: bytes) -> InferenceTrace:
    if len(header) > MAX_JSON_BYTES:
        raise BundleError("trace.json is too large")
    try:
        data = json.loads(header.decode("ascii"), object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BundleError(f"trace.json is not valid ASCII JSON: {error}") from None
    data = _exact(data, _TOP_KEYS, "trace.json")
    if data["format"] != TRACE_FORMAT or data["version"] != TRACE_VERSION:
        raise BundleError(f"unsupported trace format {data['format']!r} version {data['version']!r}")
    if header != _canonical(data):
        raise BundleError("trace.json is not in canonical form")
    _no_private_paths(data, "trace")
    if data["blob_bytes"] != len(blob):
        raise BundleError(f"tensors.bin has {len(blob)} bytes, trace.json says {data['blob_bytes']}")

    if not isinstance(data["tensors"], dict):
        raise BundleError("tensors must be an object")
    records = {}
    spans = []
    for key, value in data["tensors"].items():
        entry = _exact(value, _TENSOR_KEYS, f"tensors[{key!r}]")
        array = None
        storage = entry["storage"]
        if entry["availability"] in WITH_DATA:
            array, span = _read_array(key, entry, blob)
            spans.append(span)
        elif storage is not None or entry["sha256"] is not None:
            raise BundleError(f"tensor {key!r} is {entry['availability']} and must not have data")
        try:
            record = TensorRecord(
                id=key, role=entry["role"], availability=entry["availability"],
                shape=None if entry["shape"] is None else tuple(entry["shape"]),
                dtype=entry["dtype"], data=array, reason=entry["reason"],
                parameter=entry["parameter"], formula=entry["formula"],
                sources=tuple(entry["sources"]) if isinstance(entry["sources"], list) else (1,),
            )
        except TypeError as error:
            raise BundleError(f"tensor {key!r}: {error}") from None
        if thaw(record.summary) != entry["summary"]:
            raise BundleError(f"tensor {key!r}: summary does not match its data")
        records[key] = record
    spans.sort()
    for (start, end), (next_start, _) in zip(spans, spans[1:]):
        if next_start < end:
            raise BundleError("tensor data regions overlap")

    if not isinstance(data["stages"], list):
        raise BundleError("stages must be a list")
    stages = []
    for i, value in enumerate(data["stages"]):
        entry = _exact(value, _STAGE_KEYS, f"stages[{i}]")
        if not isinstance(entry["inputs"], list) or not isinstance(entry["outputs"], list):
            raise BundleError(f"stages[{i}] inputs/outputs must be lists")
        stages.append(Stage(id=entry["id"], kind=entry["kind"], layer=entry["layer"],
                            inputs=tuple(entry["inputs"]), outputs=tuple(entry["outputs"]),
                            duration_ns=entry["duration_ns"], note=entry["note"]))
    if not isinstance(data["expected_tensors"], list):
        raise BundleError("expected_tensors must be a list")
    return InferenceTrace(
        trace_id=data["trace_id"], created=data["created"], mode=data["mode"],
        complete=data["complete"], model=data["model"], backend=data["backend"],
        input=data["input"], stages=tuple(stages), tensors=records,
        expected_tensors=tuple(data["expected_tensors"]), output=data["output"],
        timing=data["timing"],
    )


def _read_array(key: str, entry: dict[str, Any], blob: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    storage, dtype, shape = entry["storage"], entry["dtype"], entry["shape"]
    if not isinstance(storage, dict) or set(storage) != {"offset", "nbytes"}:
        raise BundleError(f"tensor {key!r} needs storage {{offset, nbytes}}")
    offset, nbytes = storage["offset"], storage["nbytes"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (offset, nbytes)):
        raise BundleError(f"tensor {key!r}: offset and nbytes must be non-negative integers")
    if offset % ALIGNMENT:
        raise BundleError(f"tensor {key!r} is not {ALIGNMENT}-byte aligned")
    if offset + nbytes > len(blob):
        raise BundleError(f"tensor {key!r} extends beyond tensors.bin")
    if not isinstance(shape, list) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0
                                          for n in shape):
        raise BundleError(f"tensor {key!r}: invalid shape {shape!r}")
    try:
        np_dtype = np.dtype(dtype).newbyteorder("<")
    except TypeError:
        raise BundleError(f"tensor {key!r}: invalid dtype {dtype!r}") from None
    if np_dtype.kind not in "fiu" or int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize != nbytes:
        raise BundleError(f"tensor {key!r}: {nbytes} bytes do not fit {dtype} {shape}")
    raw = blob[offset:offset + nbytes]
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise BundleError(f"tensor {key!r}: SHA-256 mismatch")
    array = np.frombuffer(raw, dtype=np_dtype).reshape(shape).astype(np.dtype(dtype), copy=False)
    return array, (offset, offset + nbytes)


def read_trace(path: str | PathLike[str]) -> InferenceTrace:
    """Read and validate a trace bundle directory."""
    path = Path(path)
    try:
        with open(path / TRACE_FILE, "rb") as file:
            header = file.read(MAX_JSON_BYTES + 1)
        with open(path / TENSOR_FILE, "rb") as file:
            blob = file.read(MAX_BLOB_BYTES + 1)
    except OSError as error:
        raise BundleError(f"could not read trace bundle {path.name!r}: {error.strerror}") from None
    if len(blob) > MAX_BLOB_BYTES:
        raise BundleError("tensors.bin is too large")
    return decode_trace(header, blob)
