"""Checkpoints: format, atomic writes, strict reading and resume compatibility (D2, D3).

Format "nnlab-checkpoint", version 1. One uncompressed `.npz` file:
- one member per backend state array, named as in `BackendState` ("model.W1",
  "optimizer.m.W1", ...), stored little-endian in C order;
- "__meta__": UTF-8 canonical JSON (sorted keys, no whitespace, ASCII) as a
  1-D uint8 array.

Metadata keys (all required, no others):
    format, format_version, kind ("latest" | "best"), run_id, created,
    status ("running" | "completed" | "early_stopped"),
    config, config_hash, trajectory_hash, config_redactions,
    seeds, ordering, dataset, environment, backend, progress, arrays,
    content_sha256
`arrays` maps each array to {dtype, shape, sha256 of its bytes}.
`content_sha256` is SHA-256 over the canonical JSON of every other key.
These hashes detect corruption, not tampering: anyone can recompute them.

Reading (`read_checkpoint`) never unpickles: every member must be stored
uncompressed, `np.load` runs with `allow_pickle=False`, and only numeric dtypes
are accepted. It checks structure, schema version, hashes, finiteness and the
internal consistency of the run (history, counters, model selection replayed
from the history, validation schedule, status). Anything wrong raises
`CheckpointError`. Compatibility with the run being resumed is a separate,
side-effect-free step (`check_resume`, raising `ResumeMismatchError`).

Hashes kept apart:
- `config_hash`: the whole configuration, as given to the run that saved it.
- `trajectory_hash`: what decides the numbers (config.TRAJECTORY_EXCLUDED is
  left out); resuming requires it to be equal.
- dataset fingerprint: the content of the generated data; resuming requires it
  to be equal.
`checkpoint.root_dir` is the one free-form path in a configuration. It is
stored redacted (listed in `config_redactions`), so the stored configuration
reproduces `trajectory_hash`, but `config_hash` only when nothing was redacted.

Writing (`atomic_write`), in order:
1. a new temporary file in the destination directory (`tempfile.mkstemp`:
   unpredictable name, exclusive create, mode 0600);
2. write everything, then F_FULLFSYNC where the platform has it (macOS), else
   fsync; F_FULLFSYNC falls back to fsync if the file system refuses it;
3. close, read the temporary file back and verify it (byte-identical and a
   full `read_checkpoint`);
4. `os.replace` onto the destination, which replaces an existing file
   atomically on the same POSIX file system;
5. sync the directory (F_FULLFSYNC or fsync) where the platform allows it.
Before step 4 any failure, including KeyboardInterrupt, deletes the temporary
file and leaves the destination untouched. Leftover temporary files from a
killed process are reported by `stale_temporaries`, never deleted here.

Durability limits: the read-back in step 3 reads through the operating
system's cache, so it proves what the OS will write, not what is on the
medium. fsync without F_FULLFSYNC may leave data in a drive's volatile cache.
If the directory cannot be synced (`WriteReport.directory_synced` is False) the
replacement itself may be lost on power failure; the old or the new file then
survives, never a mixture. Network and FUSE file systems may weaken all of this.
"""

import dataclasses
import errno
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from nnlab.data.dataset import FINGERPRINT_FORMAT, SPLIT_ALGORITHM
from nnlab.data.synthetic import GENERATOR_VERSIONS
from nnlab.training.backend import Backend, BackendState, BackendStateError
from nnlab.training.config import TRAJECTORY_EXCLUDED, RunConfig
from nnlab.training.early_stopping import ModelSelector
from nnlab.training.environment import describe_environment
from nnlab.training.errors import CheckpointError, ConfigError, ResumeMismatchError, TrainingError
from nnlab.training.events import format_timestamp, parse_timestamp, redact_paths
from nnlab.training.metrics import EpochMetrics, EvalMetrics
from nnlab.training.seeding import RandomStreams

try:  # POSIX only; Windows falls back to os.fsync and skips directory syncs.
    import fcntl
except ImportError:  # pragma: no cover - not reachable on macOS/Linux
    fcntl = None  # type: ignore[assignment]

FORMAT: Final = "nnlab-checkpoint"
FORMAT_VERSION: Final = 1
META_KEY: Final = "__meta__"
KINDS: Final = ("latest", "best")
STATUSES: Final = ("running", "completed", "early_stopped")
CHECKPOINT_DIR: Final = "checkpoints"
TEMP_MARKER: Final = ".tmp-"
MAX_META_BYTES: Final = 64 * 2**20
MAX_FILE_BYTES: Final = 2**31

_ALLOWED_DTYPES: Final = frozenset(
    {"|b1", "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "<f2", "<f4", "<f8"}
)
_ARRAY_NAME: Final = re.compile(r"model\.[A-Za-z0-9_]+|optimizer\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+")
_RUN_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_FINGERPRINT: Final = re.compile(r"sha256:[0-9a-f]{64}")
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")
_UNSUPPORTED_SYNC: Final = frozenset(
    {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOTTY, errno.EBADF}
)
_EPOCH_FIELDS: Final = ("epoch", "loss", "correct", "samples", "batches", "duration_s",
                        "learning_rate")
_EVAL_FIELDS: Final = ("split", "epoch", "loss", "correct", "samples", "duration_s")
_REDACTABLE: Final = (("checkpoint", "root_dir"),)

_META_KEYS: Final = frozenset({
    "format", "format_version", "kind", "run_id", "created", "status", "config", "config_hash",
    "trajectory_hash", "config_redactions", "seeds", "ordering", "dataset", "environment",
    "backend", "progress", "arrays", "content_sha256",
})


# --- small helpers ----------------------------------------------------------


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _plain(value: Any) -> Any:
    """Plain dicts and lists from mappings and tuples (frozen state metadata, records)."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def content_digest(meta: Mapping[str, Any]) -> str:
    """The `content_sha256` of metadata: SHA-256 of canonical JSON without that key."""
    body = {key: value for key, value in meta.items() if key != "content_sha256"}
    return hashlib.sha256(_canonical(_plain(body)).encode("ascii")).hexdigest()


def array_digest(array: np.ndarray) -> str:
    """SHA-256 of an array's bytes, little-endian and C order."""
    little = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return hashlib.sha256(np.ascontiguousarray(little).tobytes()).hexdigest()


def _little_endian(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))


def _same_json(a: Any, b: Any) -> bool:
    """Equality that also tells true from 1 and 1 from 1.0, as JSON does."""
    return _canonical(_plain(a)) == _canonical(_plain(b))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError("checkpoint metadata has a duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise CheckpointError(f"checkpoint metadata contains {name}; every number must be finite")


# Strict readers for metadata. They raise CheckpointError and never echo long values.

def _obj(value: Any, name: str, keys: Iterable[str]) -> dict[str, Any]:
    keys = set(keys)
    if not isinstance(value, dict):
        raise CheckpointError(f"{name} must be a JSON object, got {type(value).__name__}")
    if set(value) != keys:
        missing = sorted(keys - set(value))
        unknown = sorted(set(value) - keys)
        raise CheckpointError(f"{name}: missing key(s) {missing}, unknown key(s) {unknown}")
    return value


def _int(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CheckpointError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _str(value: Any, name: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or (pattern is not None and not pattern.fullmatch(value)):
        raise CheckpointError(f"{name} is not a valid string")
    return value


def _choice(value: Any, name: str, choices: Iterable[str]) -> str:
    choices = tuple(choices)
    if not isinstance(value, str) or value not in choices:
        raise CheckpointError(f"{name} must be one of {list(choices)}, got {value!r}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise CheckpointError(f"{name} must be true or false, got {value!r}")
    return value


# --- records <-> JSON ---------------------------------------------------------


def _epoch_metrics(value: Any, name: str) -> EpochMetrics:
    data = _obj(value, name, (*_EPOCH_FIELDS, "accuracy", "samples_per_s"))
    try:
        metrics = EpochMetrics(**{key: data[key] for key in _EPOCH_FIELDS})
    except (TrainingError, TypeError) as error:
        raise CheckpointError(f"{name} is not valid: {error}") from None
    if not _same_json(dataclasses.asdict(metrics), data):
        raise CheckpointError(f"{name} holds derived values that do not match its counts")
    return metrics


def _eval_metrics(value: Any, name: str, *, epoch: int) -> EvalMetrics:
    data = _obj(value, name, (*_EVAL_FIELDS, "accuracy"))
    try:
        metrics = EvalMetrics(**{key: data[key] for key in _EVAL_FIELDS})
    except (TrainingError, TypeError) as error:
        raise CheckpointError(f"{name} is not valid: {error}") from None
    if not _same_json(dataclasses.asdict(metrics), data):
        raise CheckpointError(f"{name} holds derived values that do not match its counts")
    if metrics.split != "val" or metrics.epoch != epoch:
        raise CheckpointError(f"{name} must be the validation of epoch {epoch}")
    return metrics


def _record_json(record: Any) -> dict[str, Any]:
    """Any object with the fields of `trainer.EpochRecord`."""
    return {
        "epoch": record.epoch,
        "train": dataclasses.asdict(record.train),
        "val": None if record.val is None else dataclasses.asdict(record.val),
        "improved": record.improved,
        "best_epoch": record.best_epoch,
    }


# --- building -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Progress:
    """The trainer's state at a completed epoch boundary.

    `history` holds objects with the fields of `trainer.EpochRecord`;
    `selector` is `ModelSelector.state_dict()`.
    """

    status: str
    epochs_completed: int
    step: int
    samples_seen: int
    baseline: EvalMetrics | None
    history: tuple[Any, ...]
    selector: Mapping[str, Any]


def _redacted_config(config: RunConfig) -> tuple[dict[str, Any], list[str]]:
    data = config.to_dict()
    redactions = []
    for section, key in _REDACTABLE:
        value = data[section][key]
        clean = redact_paths(value)
        if clean != value:
            data[section][key] = clean
            redactions.append(f"{section}.{key}")
    return data, redactions


def _dataset_meta(fingerprint: str, sizes: Mapping[str, int], config: RunConfig) -> dict[str, Any]:
    return {
        "fingerprint": fingerprint,
        "sizes": {name: int(sizes[name]) for name in ("train", "val", "test")},
        "fingerprint_format": FINGERPRINT_FORMAT,
        "generator_version": GENERATOR_VERSIONS[config.data.kind],
        "split_algorithm": SPLIT_ALGORITHM,
    }


def _ordering_meta(config: RunConfig, next_epoch: int) -> dict[str, Any]:
    training = config.training
    return {
        "stream": "shuffle",
        "next_epoch": next_epoch,
        "shuffle": training.shuffle,
        "batch_size": training.batch_size,
        "drop_last": training.drop_last,
    }


def _no_private_paths(value: Any, name: str) -> None:
    if isinstance(value, str):
        if redact_paths(value) != value:
            raise CheckpointError(f"{name} contains a user-specific or absolute path")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _no_private_paths(key, f"a key of {name}")
            _no_private_paths(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _no_private_paths(item, f"{name}[{i}]")


def encode_checkpoint(
    *,
    kind: str,
    run_id: str,
    config: RunConfig,
    dataset_fingerprint: str,
    dataset_sizes: Mapping[str, int],
    backend_description: Mapping[str, Any],
    state: BackendState,
    progress: Progress,
    created: datetime | None = None,
    environment: Mapping[str, Any] | None = None,
) -> bytes:
    """The bytes of a checkpoint file. The result is checked with `decode_checkpoint`."""
    _choice(kind, "kind", KINDS)
    if not isinstance(config, RunConfig):
        raise CheckpointError(f"config must be a RunConfig, got {type(config).__name__}")
    if not isinstance(state, BackendState):
        raise CheckpointError(f"state must be a BackendState, got {type(state).__name__}")
    config_data, redactions = _redacted_config(config)
    arrays = {name: _little_endian(array) for name, array in state.arrays.items()}
    for name in arrays:
        if not _ARRAY_NAME.fullmatch(name):
            raise CheckpointError(f"backend array name {name!r} is not a checkpoint array name")
    meta: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "run_id": run_id,
        "created": format_timestamp(created or datetime.now(timezone.utc)),
        "status": progress.status,
        "config": config_data,
        "config_hash": config.config_hash(),
        "trajectory_hash": config.trajectory_hash(),
        "config_redactions": redactions,
        "seeds": RandomStreams.from_config(config).describe(),
        "ordering": _ordering_meta(config, progress.epochs_completed + 1),
        "dataset": _dataset_meta(dataset_fingerprint, dataset_sizes, config),
        "environment": _plain(describe_environment() if environment is None else environment),
        "backend": {"description": _plain(backend_description), "state_meta": _plain(state.meta)},
        "progress": {
            "epochs_completed": progress.epochs_completed,
            "step": progress.step,
            "samples_seen": progress.samples_seen,
            "baseline": None if progress.baseline is None else dataclasses.asdict(progress.baseline),
            "history": [_record_json(record) for record in progress.history],
            "selector": _plain(progress.selector),
        },
        "arrays": {
            name: {"dtype": array.dtype.str, "shape": list(array.shape), "sha256": array_digest(array)}
            for name, array in arrays.items()
        },
    }
    _no_private_paths(meta, "checkpoint metadata")
    meta["content_sha256"] = content_digest(meta)
    try:
        meta_bytes = _canonical(meta).encode("ascii")
    except ValueError as error:  # NaN or infinity in metadata
        raise CheckpointError(f"checkpoint metadata is not finite JSON: {error}") from None
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays,
             **{META_KEY: np.frombuffer(meta_bytes, dtype=np.uint8)})
    data = buffer.getvalue()
    decode_checkpoint(data)  # never hand out bytes this module would refuse to read
    return data


# --- reading ------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class Checkpoint:
    """A checkpoint that passed every check of `decode_checkpoint`. Immutable.

    `state` shares no memory with the file or with any backend; `history`
    entries are mappings with the fields of `trainer.EpochRecord`.
    """

    name: str
    kind: str
    run_id: str
    status: str
    created: str
    config: RunConfig
    config_hash: str
    trajectory_hash: str
    config_redactions: tuple[str, ...]
    dataset_fingerprint: str
    dataset_sizes: Mapping[str, int]
    environment_json: str
    backend_description_json: str
    state: BackendState
    epochs_completed: int
    step: int
    samples_seen: int
    baseline: EvalMetrics | None
    history: tuple[Mapping[str, Any], ...]
    selector_json: str
    meta_json: str

    @property
    def environment(self) -> dict[str, Any]:
        return json.loads(self.environment_json)

    @property
    def backend_description(self) -> dict[str, Any]:
        return json.loads(self.backend_description_json)

    @property
    def selector(self) -> dict[str, Any]:
        return json.loads(self.selector_json)

    @property
    def meta(self) -> dict[str, Any]:
        return json.loads(self.meta_json)

    @property
    def relative_path(self) -> str:
        """How events name this file: "checkpoints/<name>" inside a run directory."""
        return f"{CHECKPOINT_DIR}/{self.name}"


def read_checkpoint(path: str | PathLike[str]) -> Checkpoint:
    """Read and fully validate a checkpoint file. Raises CheckpointError."""
    path = Path(path)
    try:
        with open(path, "rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise CheckpointError(f"could not read checkpoint {path.name!r}: {error.strerror}") from None
    if len(data) > MAX_FILE_BYTES:
        raise CheckpointError(f"checkpoint {path.name!r} is larger than {MAX_FILE_BYTES} bytes")
    return decode_checkpoint(data, name=path.name)


def _load_members(data: bytes) -> dict[str, np.ndarray]:
    """Every member of the npz, after checking the zip structure. Never unpickles."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(set(names)) != len(names):
                raise CheckpointError("the checkpoint archive has duplicate members")
            for info in infos:
                if info.compress_type != zipfile.ZIP_STORED:
                    raise CheckpointError("checkpoint members must be stored uncompressed")
                if info.flag_bits & 0x1:
                    raise CheckpointError("checkpoint members must not be encrypted")
                if not info.filename.endswith(".npy") or "/" in info.filename:
                    raise CheckpointError("the checkpoint archive has a member that is not an array")
            if sum(info.file_size for info in infos) > len(data):
                raise CheckpointError("the checkpoint archive declares more data than it holds")
    except zipfile.BadZipFile as error:
        raise CheckpointError(f"not a valid checkpoint archive: {error}") from None
    members: dict[str, np.ndarray] = {}
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            for name in npz.files:
                members[name] = npz[name]
    except CheckpointError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError) as error:
        raise CheckpointError(f"a checkpoint array could not be read: {type(error).__name__}: "
                              f"{redact_paths(str(error))[:300]}") from None
    return members


def _parse_meta(array: np.ndarray) -> dict[str, Any]:
    if array.dtype != np.uint8 or array.ndim != 1:
        raise CheckpointError(f"{META_KEY} must be a 1-D uint8 array")
    if array.size > MAX_META_BYTES:
        raise CheckpointError(f"{META_KEY} is larger than {MAX_META_BYTES} bytes")
    try:
        meta = json.loads(array.tobytes().decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                          parse_constant=_reject_constant)
    except CheckpointError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise CheckpointError(f"{META_KEY} is not valid JSON: {type(error).__name__}") from None
    if not isinstance(meta, dict):
        raise CheckpointError(f"{META_KEY} must be a JSON object")
    return meta


def decode_checkpoint(data: bytes, *, name: str = "checkpoint.npz") -> Checkpoint:
    """Validate checkpoint bytes completely (see the module docstring)."""
    members = _load_members(data)
    if META_KEY not in members:
        raise CheckpointError(f"the checkpoint has no {META_KEY} member")
    meta = _parse_meta(members.pop(META_KEY))

    if meta.get("format") != FORMAT:
        raise CheckpointError(f"not an {FORMAT} file")
    version = meta.get("format_version")
    if version != FORMAT_VERSION or isinstance(version, bool):
        raise CheckpointError(
            f"checkpoint format_version {version!r} is not supported; this version reads "
            f"{FORMAT_VERSION}"
        )
    _obj(meta, "checkpoint metadata", _META_KEYS)
    if not isinstance(meta["content_sha256"], str) or meta["content_sha256"] != content_digest(meta):
        raise CheckpointError("checkpoint metadata does not match its content_sha256")

    kind = _choice(meta["kind"], "kind", KINDS)
    run_id = _str(meta["run_id"], "run_id", _RUN_ID)
    created = _str(meta["created"], "created")
    try:
        parse_timestamp(created)
    except TrainingError:
        raise CheckpointError("created is not a valid timestamp") from None
    status = _choice(meta["status"], "status", STATUSES)

    config = _check_config(meta)
    arrays = _check_arrays(meta["arrays"], members)
    backend = _obj(meta["backend"], "backend", ("description", "state_meta"))
    if not isinstance(backend["description"], dict):
        raise CheckpointError("backend.description must be a JSON object")
    try:
        state = BackendState(arrays=arrays, meta=backend["state_meta"])
    except BackendStateError as error:
        raise CheckpointError(f"the stored backend state is malformed: {error}") from None
    if not isinstance(meta["environment"], dict):
        raise CheckpointError("environment must be a JSON object")
    dataset = _check_dataset(meta["dataset"])
    progress = _check_progress(meta["progress"], config, status, state, dataset["sizes"]["train"])
    _check_ordering(meta["ordering"], config, progress["epochs_completed"])

    return Checkpoint(
        name=name, kind=kind, run_id=run_id, status=status, created=created, config=config,
        config_hash=meta["config_hash"], trajectory_hash=meta["trajectory_hash"],
        config_redactions=tuple(meta["config_redactions"]),
        dataset_fingerprint=dataset["fingerprint"], dataset_sizes=MappingProxyType(dataset["sizes"]),
        environment_json=_canonical(meta["environment"]),
        backend_description_json=_canonical(backend["description"]),
        state=state, epochs_completed=progress["epochs_completed"], step=progress["step"],
        samples_seen=progress["samples_seen"], baseline=progress["baseline"],
        history=progress["history"], selector_json=_canonical(progress["selector"]),
        meta_json=_canonical(meta),
    )


def _check_config(meta: dict[str, Any]) -> RunConfig:
    redactions = meta["config_redactions"]
    allowed = {f"{section}.{key}" for section, key in _REDACTABLE}
    if (not isinstance(redactions, list) or len(set(redactions)) != len(redactions)
            or not set(redactions) <= allowed):
        raise CheckpointError(f"config_redactions must be a list drawn from {sorted(allowed)}")
    try:
        config = RunConfig.from_dict(meta["config"])
    except (ConfigError, TypeError) as error:
        raise CheckpointError(f"the stored configuration is invalid: {error}") from None
    if meta["trajectory_hash"] != config.trajectory_hash():
        raise CheckpointError("trajectory_hash does not match the stored configuration")
    config_hash = _str(meta["config_hash"], "config_hash", _FINGERPRINT)
    if not redactions and config_hash != config.config_hash():
        raise CheckpointError("config_hash does not match the stored configuration")
    if not _same_json(meta["seeds"], RandomStreams.from_config(config).describe()):
        raise CheckpointError("seeds do not match the stored configuration's random streams")
    return config


def _check_arrays(index: Any, members: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not isinstance(index, dict):
        raise CheckpointError("arrays must be a JSON object")
    if set(index) != set(members):
        raise CheckpointError(
            "the arrays in the file do not match the metadata: "
            f"missing {sorted(set(index) - set(members))}, "
            f"unlisted {sorted(set(members) - set(index))}"
        )
    if not members:
        raise CheckpointError("the checkpoint holds no arrays")
    arrays = {}
    for name, entry in index.items():
        if not _ARRAY_NAME.fullmatch(name):
            raise CheckpointError(f"{name!r} is not a checkpoint array name")
        entry = _obj(entry, f"arrays[{name!r}]", ("dtype", "shape", "sha256"))
        array = members[name]
        if entry["dtype"] not in _ALLOWED_DTYPES:
            raise CheckpointError(f"{name} has the unsupported dtype {entry['dtype']!r}")
        if array.dtype.str != entry["dtype"]:
            raise CheckpointError(f"{name} is stored as {array.dtype.str}, metadata says {entry['dtype']}")
        shape = entry["shape"]
        if not isinstance(shape, list) or [_int(s, f"{name} shape") for s in shape] != list(array.shape):
            raise CheckpointError(f"{name} has shape {array.shape}, metadata says {shape}")
        if _str(entry["sha256"], f"{name} sha256", _DIGEST) != array_digest(array):
            raise CheckpointError(f"{name} does not match its sha256 (the file is corrupted)")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise CheckpointError(f"{name} contains NaN or infinity")
        arrays[name] = array
    for name, array in arrays.items():
        if name.startswith("optimizer."):
            param = "model." + name.rsplit(".", 1)[1]
            reference = arrays.get(param)
            if reference is None or (reference.shape, reference.dtype) != (array.shape, array.dtype):
                raise CheckpointError(f"{name} does not match a parameter of the same shape and dtype")
    if not any(name.startswith("model.") for name in arrays):
        raise CheckpointError("the checkpoint holds no model parameters")
    return arrays


def _check_dataset(value: Any) -> dict[str, Any]:
    data = _obj(value, "dataset", ("fingerprint", "sizes", "fingerprint_format",
                                   "generator_version", "split_algorithm"))
    _str(data["fingerprint"], "dataset.fingerprint", _FINGERPRINT)
    sizes = _obj(data["sizes"], "dataset.sizes", ("train", "val", "test"))
    for split, size in sizes.items():
        _int(size, f"dataset.sizes.{split}", minimum=1)
    _str(data["fingerprint_format"], "dataset.fingerprint_format")
    _int(data["generator_version"], "dataset.generator_version", minimum=1)
    _str(data["split_algorithm"], "dataset.split_algorithm")
    return data


def _check_ordering(value: Any, config: RunConfig, epochs_completed: int) -> None:
    data = _obj(value, "ordering", ("stream", "next_epoch", "shuffle", "batch_size", "drop_last"))
    if not _same_json(data, _ordering_meta(config, epochs_completed + 1)):
        raise CheckpointError("ordering does not match the configuration and the completed epochs")


def _check_progress(value: Any, config: RunConfig, status: str, state: BackendState,
                    train_size: int) -> dict[str, Any]:
    """Counters, history, selector and status must tell one consistent story.

    Every recorded epoch must be complete: all its batches and samples.
    """
    data = _obj(value, "progress", ("epochs_completed", "step", "samples_seen", "baseline",
                                    "history", "selector"))
    completed = _int(data["epochs_completed"], "progress.epochs_completed", minimum=1)
    step = _int(data["step"], "progress.step", minimum=1)
    samples_seen = _int(data["samples_seen"], "progress.samples_seen", minimum=1)
    baseline = None if data["baseline"] is None else _eval_metrics(
        data["baseline"], "progress.baseline", epoch=0)
    records = data["history"]
    if not isinstance(records, list) or len(records) != completed:
        raise CheckpointError(
            f"progress.history must list every completed epoch ({completed}); "
            "a checkpoint is only valid at an epoch boundary"
        )
    if completed > config.training.epochs:
        raise CheckpointError(f"{completed} epochs completed, more than the configured "
                              f"{config.training.epochs}")

    settings = config.training
    full_samples = train_size - (train_size % settings.batch_size if settings.drop_last else 0)
    full_batches = -(-full_samples // settings.batch_size)
    selector = ModelSelector.from_config(config.early_stopping)
    history = []
    stopped = False
    for number, raw in enumerate(records, start=1):
        name = f"progress.history[{number - 1}]"
        record = _obj(raw, name, ("epoch", "train", "val", "improved", "best_epoch"))
        if not _same_json(record["epoch"], number):
            raise CheckpointError(f"{name} must be epoch {number}")
        train = _epoch_metrics(record["train"], f"{name}.train")
        if train.epoch != number:
            raise CheckpointError(f"{name}.train must be epoch {number}")
        if (train.samples, train.batches) != (full_samples, full_batches):
            raise CheckpointError(
                f"{name}.train covers {train.samples} samples in {train.batches} batches, not a "
                f"complete epoch ({full_samples} in {full_batches}); checkpoints exist only at "
                "epoch boundaries"
            )
        val = None if record["val"] is None else _eval_metrics(record["val"], f"{name}.val",
                                                               epoch=number)
        if stopped:
            raise CheckpointError(f"{name} follows an epoch at which early stopping triggered")
        improved = _bool(record["improved"], f"{name}.improved")
        if val is None:
            if number % settings.validate_every == 0:
                raise CheckpointError(f"{name} should have been validated (validate_every "
                                      f"{settings.validate_every})")
            expected_improved = False
        else:
            monitored = val.loss if selector.monitor == "val_loss" else val.accuracy
            decision = selector.update(monitored, number)
            expected_improved, stopped = decision.improved, decision.should_stop
        if improved != expected_improved or not _same_json(record["best_epoch"], selector.best_epoch):
            raise CheckpointError(f"{name} disagrees with model selection replayed from the history")
        history.append(MappingProxyType({"epoch": number, "train": train, "val": val,
                                         "improved": improved, "best_epoch": selector.best_epoch}))

    if not _same_json(data["selector"], selector.state_dict()):
        raise CheckpointError("progress.selector does not match model selection replayed "
                              "from the history")
    expected_status = ("early_stopped" if stopped
                       else "completed" if completed == settings.epochs else "running")
    if status != expected_status:
        raise CheckpointError(f"status {status!r} does not match the history ({expected_status!r})")
    if completed == settings.epochs and history[-1]["val"] is None:
        raise CheckpointError("the last configured epoch must have been validated")
    if step != sum(r["train"].batches for r in history):
        raise CheckpointError("progress.step does not equal the batches of the completed epochs")
    if samples_seen != sum(r["train"].samples for r in history):
        raise CheckpointError("progress.samples_seen does not equal the samples of the completed epochs")
    optimizer = state.meta.get("optimizer")
    if isinstance(optimizer, Mapping) and "t" in optimizer and optimizer["t"] != step:
        raise CheckpointError(f"the optimizer step counter ({optimizer['t']}) differs from "
                              f"progress.step ({step})")
    return {"epochs_completed": completed, "step": step, "samples_seen": samples_seen,
            "baseline": baseline, "history": tuple(history), "selector": selector.state_dict()}


# --- resume compatibility -----------------------------------------------------


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            result.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return result
    return {prefix: value}


def environment_differences(saved: Mapping[str, Any], current: Mapping[str, Any]) -> tuple[str, ...]:
    """Readable "key: saved -> current" lines for every differing environment value."""
    a, b = _flatten(saved), _flatten(current)
    return tuple(f"{key}: {a.get(key, '<absent>')!r} -> {b.get(key, '<absent>')!r}"
                 for key in sorted(set(a) | set(b)) if a.get(key, "<absent>") != b.get(key, "<absent>"))


class EnvironmentChangedWarning(UserWarning):
    """Resuming in an environment that differs from the one that wrote the checkpoint."""


@dataclasses.dataclass(frozen=True)
class ResumeReport:
    """What `check_resume` found. Mismatches that forbid resuming raise instead.

    `environment_differences` lists every difference from the environment that
    wrote the checkpoint (Python, NumPy, OS, machine, BLAS/LAPACK build
    configuration, thread variables). Only when it is empty is there a basis
    for expecting a bit-identical continuation; even then the BLAS library
    actually loaded is not inspected (see `environment`).
    """

    checkpoint: str
    kind: str
    from_epoch: int
    config_hash_matches: bool
    changed_settings: tuple[str, ...]
    environment_differences: tuple[str, ...]

    @property
    def bit_exact_basis(self) -> bool:
        return not self.environment_differences


def check_resume(
    checkpoint: Checkpoint,
    *,
    config: RunConfig,
    run_id: str,
    dataset_fingerprint: str,
    dataset_sizes: Mapping[str, int],
    backend: Backend,
    environment: Mapping[str, Any] | None = None,
) -> ResumeReport:
    """Check that `checkpoint` may continue this run. Changes nothing; raises ResumeMismatchError.

    Besides identity (run id, trajectory hash, dataset, backend), the stored
    history must be what an uninterrupted run with `config.training.epochs`
    would have produced so far: an epoch validated off the validate_every
    schedule (because it was a shorter run's final epoch) makes an extension
    non-equivalent and is rejected.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError(f"checkpoint must be a Checkpoint, got {type(checkpoint).__name__}")
    if checkpoint.run_id != run_id:
        raise ResumeMismatchError(f"the checkpoint belongs to run {checkpoint.run_id!r}, not {run_id!r}")
    if checkpoint.trajectory_hash != config.trajectory_hash():
        raise ResumeMismatchError(
            "trajectory_hash differs: the configuration changes how training computes "
            f"(checkpoint {checkpoint.trajectory_hash}, now {config.trajectory_hash()}). Only "
            f"{', '.join('.'.join(filter(None, k)) for k in TRAJECTORY_EXCLUDED)} may change."
        )
    if checkpoint.dataset_fingerprint != dataset_fingerprint:
        raise ResumeMismatchError(
            f"dataset fingerprint differs (checkpoint {checkpoint.dataset_fingerprint}, "
            f"now {dataset_fingerprint})"
        )
    sizes = {name: int(dataset_sizes[name]) for name in ("train", "val", "test")}
    if sizes != dict(checkpoint.dataset_sizes):
        raise ResumeMismatchError(f"dataset sizes differ: {dict(checkpoint.dataset_sizes)} -> {sizes}")
    if checkpoint.status == "early_stopped":
        raise ResumeMismatchError("the run stopped early; an early-stopped run cannot be resumed")
    if checkpoint.epochs_completed >= config.training.epochs:
        raise ResumeMismatchError(
            f"the checkpoint has already completed {checkpoint.epochs_completed} epoch(s); "
            f"raise training.epochs (now {config.training.epochs}) to continue"
        )

    off_schedule = [entry["epoch"] for entry in checkpoint.history
                    if entry["val"] is not None
                    and entry["epoch"] % config.training.validate_every != 0]
    if off_schedule:
        # Such an epoch was validated only because it was the configured last epoch.
        # A run with more epochs would not have validated it, so history, model
        # selection and early stopping could differ even with identical parameters.
        raise ResumeMismatchError(
            f"epoch(s) {off_schedule} were validated only because they were the final epoch of a "
            f"shorter run (validate_every={config.training.validate_every}); an uninterrupted run "
            f"with epochs={config.training.epochs} would not have validated them, so extending "
            "this run would not be equivalent. Start a new run with the larger epoch count, or "
            "plan runs to be extended with epochs set to a multiple of validate_every."
        )

    saved = checkpoint.backend_description
    current = _plain(backend.describe())
    saved.pop("versions", None)
    current.pop("versions", None)  # versions are compared as environment differences
    if saved != current:
        raise ResumeMismatchError(f"the backend differs from the one that wrote the checkpoint: "
                                  f"{saved} -> {current}")
    reference = backend.state_dict()
    expected = {k: v for k, v in reference.arrays.items() if k.startswith("model.")}
    stored = {k: v for k, v in checkpoint.state.arrays.items() if k.startswith("model.")}
    if set(expected) != set(stored) or any(
        (expected[k].shape, expected[k].dtype) != (stored[k].shape, stored[k].dtype) for k in expected
    ):
        raise ResumeMismatchError("the model parameters in the checkpoint do not fit this model")

    old, new = checkpoint.config.to_dict(), config.to_dict()
    changed = tuple(
        ".".join(filter(None, (section, key)))
        for section, key in TRAJECTORY_EXCLUDED
        if (old if section is None else old[section])[key]
        != (new if section is None else new[section])[key]
        and f"{section}.{key}" not in checkpoint.config_redactions
    )
    differences = environment_differences(
        checkpoint.environment, describe_environment() if environment is None else environment)
    return ResumeReport(
        checkpoint=checkpoint.relative_path,
        kind=checkpoint.kind,
        from_epoch=checkpoint.epochs_completed,
        config_hash_matches=checkpoint.config_hash == config.config_hash(),
        changed_settings=changed,
        environment_differences=differences,
    )


# --- atomic writing -------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class WriteReport:
    """How a file was published. `file_sync`/`directory_sync`: "F_FULLFSYNC", "fsync" or None."""

    bytes: int
    file_sync: str
    directory_sync: str | None

    @property
    def directory_synced(self) -> bool:
        return self.directory_sync is not None


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(errno.EIO, "no bytes could be written")
        view = view[written:]


def _sync_fd(fd: int) -> str:
    """Flush a descriptor to stable storage as far as the platform allows."""
    if fcntl is not None and hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return "F_FULLFSYNC"
        except OSError as error:
            if error.errno not in _UNSUPPORTED_SYNC:
                raise
    os.fsync(fd)
    return "fsync"


def _sync_directory(directory: Path) -> str | None:
    """Sync a directory so a rename in it survives power loss. None if unsupported here."""
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except (PermissionError, IsADirectoryError):  # Windows cannot open directories
        return None
    try:
        return _sync_fd(fd)
    except OSError as error:
        if error.errno in _UNSUPPORTED_SYNC:
            return None
        raise
    finally:
        os.close(fd)


def _replace(source: Path, destination: Path) -> None:
    os.replace(source, destination)


def _discard(path: Path, error: BaseException) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as second:
        error.add_note(f"the temporary file {path.name!r} could not be removed: {second.strerror}")


def atomic_write(
    path: str | PathLike[str], data: bytes, *, verify: Callable[[Path], None] | None = None
) -> WriteReport:
    """Publish `data` at `path` atomically and durably (see the module docstring).

    `verify(temporary_path)` runs after the temporary file is complete and
    closed; if it raises, nothing is published. Raises CheckpointError for I/O
    errors; any other exception (including KeyboardInterrupt) propagates after
    the temporary file is removed.
    """
    path = Path(path)
    directory = path.parent
    if not directory.is_dir():
        raise CheckpointError(f"the checkpoint directory for {path.name!r} does not exist")
    try:
        fd, name = tempfile.mkstemp(prefix=f".{path.name}{TEMP_MARKER}", dir=directory)
    except OSError as error:
        raise CheckpointError(f"could not create a temporary file for {path.name!r}: "
                              f"{error.strerror}") from None
    temporary = Path(name)
    published = False
    try:
        try:
            _write_all(fd, data)
            file_sync = _sync_fd(fd)
        finally:
            os.close(fd)
        with open(temporary, "rb") as file:
            if file.read() != data:
                raise CheckpointError(f"the temporary file for {path.name!r} does not read back "
                                      "as written")
        if verify is not None:
            verify(temporary)
        _replace(temporary, path)
        published = True
        directory_sync = _sync_directory(directory)
    except BaseException as error:
        if not published:
            _discard(temporary, error)
        if isinstance(error, OSError):
            stage = "after publishing it (syncing the directory)" if published else "before publishing"
            wrapped = CheckpointError(f"writing {path.name!r} failed {stage}: {error.strerror or error}")
            for note in getattr(error, "__notes__", ()):
                wrapped.add_note(note)
            raise wrapped from error
        raise
    return WriteReport(bytes=len(data), file_sync=file_sync, directory_sync=directory_sync)


def stale_temporaries(directory: str | PathLike[str]) -> tuple[str, ...]:
    """Names of temporary files a killed writer left behind. They are never deleted here."""
    directory = Path(directory)
    if not directory.is_dir():
        return ()
    return tuple(sorted(p.name for p in directory.iterdir()
                        if p.name.startswith(".") and TEMP_MARKER in p.name))


@dataclasses.dataclass(frozen=True)
class SavedCheckpoint:
    kind: str
    relative_path: str
    report: WriteReport


class CheckpointWriter:
    """Writes `latest` and `best` into `<run_dir>/checkpoints/`. It decides how, not when.

    `run_dir` must exist; the `checkpoints` directory is created if needed.
    `clock` gives the `created` time (UTC).
    """

    def __init__(self, run_dir: str | PathLike[str], *,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        run_dir = Path(run_dir)
        if not run_dir.is_dir():
            raise CheckpointError("the run directory does not exist")
        self.directory = run_dir / CHECKPOINT_DIR
        try:
            self.directory.mkdir(exist_ok=True)
        except OSError as error:
            raise CheckpointError(f"could not create the checkpoint directory: {error.strerror}") from None
        self.clock = clock

    def path(self, kind: str) -> Path:
        return self.directory / f"{_choice(kind, 'kind', KINDS)}.npz"

    def write(self, kind: str, data: bytes) -> SavedCheckpoint:
        """Publish checkpoint bytes as `kind` after verifying the written file."""
        path = self.path(kind)

        def verify(temporary: Path) -> None:
            checkpoint = read_checkpoint(temporary)
            if checkpoint.kind != kind:
                raise CheckpointError(f"a {checkpoint.kind!r} checkpoint cannot be saved as {kind!r}")

        report = atomic_write(path, data, verify=verify)
        return SavedCheckpoint(kind=kind, relative_path=f"{CHECKPOINT_DIR}/{path.name}",
                               report=report)


__all__ = [
    "CHECKPOINT_DIR", "Checkpoint", "CheckpointWriter", "EnvironmentChangedWarning", "FORMAT", "FORMAT_VERSION", "KINDS",
    "Progress", "ResumeReport", "SavedCheckpoint", "WriteReport", "atomic_write", "check_resume",
    "decode_checkpoint", "encode_checkpoint", "environment_differences", "read_checkpoint",
    "stale_temporaries",
]
