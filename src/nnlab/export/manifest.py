"""The export manifest and parameter file: writing and strict reading (no coremltools)."""

import hashlib
import json
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any, Final

import numpy as np

from nnlab.inference.model import ModelSnapshot, compute_model_id, snapshot_from_params

EXPORT_FORMAT: Final = "nnlab-model-export"
EXPORT_VERSION: Final = 1
MANIFEST_FILE: Final = "export.json"
PARAMS_FILE: Final = "params.bin"
PACKAGE_DIR: Final = "model.mlpackage"
BATCH: Final = 8
ALIGNMENT: Final = 64


class ExportError(ValueError):
    """An export cannot be written or is invalid."""


def canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def params_blob(params: Mapping[str, np.ndarray]) -> tuple[bytes, dict[str, Any]]:
    """The params.bin bytes and, per name, shape, dtype, storage and SHA-256."""
    blob = bytearray()
    entries = {}
    for name in sorted(params):
        array = np.ascontiguousarray(params[name].astype(params[name].dtype.newbyteorder("<"),
                                                          copy=False))
        data = array.tobytes()
        blob.extend(b"\0" * (-len(blob) % ALIGNMENT))
        entries[name] = {"shape": list(array.shape), "dtype": array.dtype.name,
                         "storage": {"offset": len(blob), "nbytes": len(data)},
                         "sha256": hashlib.sha256(data).hexdigest()}
        blob.extend(data)
    return bytes(blob), entries


def package_digest(package: Path) -> str:
    """SHA-256 over (relative path, size, contents) of every file, in sorted path order."""
    digest = hashlib.sha256()
    for path in sorted(p for p in package.rglob("*") if p.is_file()):
        rel = path.relative_to(package).as_posix().encode("utf-8")
        data = path.read_bytes()
        for part in (rel, data):
            digest.update(len(part).to_bytes(8, "little"))
            digest.update(part)
    return "sha256:" + digest.hexdigest()


def read_export(directory: str | PathLike[str]) -> tuple[dict[str, Any], ModelSnapshot]:
    """The manifest and the model rebuilt from params.bin, all integrity checks applied:
    canonical JSON, format and version, parameter hashes and bounds, model_id, and the
    Core ML package digest."""
    root = Path(directory)
    try:
        header = (root / MANIFEST_FILE).read_bytes()
        blob = (root / PARAMS_FILE).read_bytes()
    except OSError as error:
        raise ExportError(f"could not read the export: {error.strerror}") from None
    try:
        manifest = json.loads(header.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExportError(f"export.json is not valid JSON: {error}") from None
    if not isinstance(manifest, dict) or manifest.get("format") != EXPORT_FORMAT \
            or manifest.get("version") != EXPORT_VERSION:
        raise ExportError("not an nnlab model export of a supported version")
    if canonical(manifest) != header:
        raise ExportError("export.json is not in canonical form")
    if manifest["params_bytes"] != len(blob):
        raise ExportError("params.bin has the wrong size")
    params = {}
    for name, entry in manifest["params"].items():
        offset, nbytes = entry["storage"]["offset"], entry["storage"]["nbytes"]
        if offset % ALIGNMENT or offset + nbytes > len(blob):
            raise ExportError(f"parameter {name!r} is out of bounds or misaligned")
        data = blob[offset:offset + nbytes]
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ExportError(f"parameter {name!r} does not match its SHA-256")
        dtype = np.dtype(entry["dtype"]).newbyteorder("<")
        params[name] = np.frombuffer(data, dtype=dtype).reshape(entry["shape"]).astype(
            np.dtype(entry["dtype"]))
    model = manifest["model"]
    if compute_model_id(model["spec"], params) != model["model_id"]:
        raise ExportError("the parameters do not match the model_id")
    if package_digest(root / PACKAGE_DIR) != manifest["coreml"]["package_sha256"]:
        raise ExportError("model.mlpackage does not match its recorded digest")
    snapshot = snapshot_from_params(params, provenance=model["provenance"])
    if snapshot.model_id != model["model_id"]:
        raise ExportError("the rebuilt model has a different model_id")
    return manifest, snapshot
