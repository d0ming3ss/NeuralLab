"""Run directories, the run manifest, and explicit recovery of an event log's unfinished last record.

Layout of one run (created by `RunDirectory.create`, never reused for another run):

    <checkpoint.root_dir>/<run_id>/
        manifest.json          run summary, rewritten atomically (this module)
        events.jsonl           append-only event log (`events.JsonlFileSink`)
        checkpoints/latest.npz checkpoints (`checkpoint.CheckpointWriter`)
        checkpoints/best.npz
        .lock                  advisory lock held while a process uses the run

Which file is authoritative:
- model and optimizer state, training progress, history and model selection:
  the checkpoint files (validated on every read);
- what happened, event by event, in every session: `events.jsonl`;
- the manifest is a SUMMARY for people and tools: identity, configuration and
  hashes, dataset, backend, environment, the latest checkpoint references and
  how each session ended. It never holds arrays. After a crash it can lag
  behind the other two by one update, which `check_consistency` tolerates and
  `reconcile` records; it is never used to restore state.

Manifest writes go through `checkpoint.atomic_write` (temporary file, sync,
read back, validate, `os.replace`), so a failed update leaves the previous
manifest in place. Every manifest is validated before it is written and when a
run is opened. It holds no absolute paths, user or host names:
`checkpoint.root_dir` is redacted like in checkpoints, error messages pass
through `events.redact_paths`, and every string is checked.

Statuses. A session is "running" from its opening event until the entry point
records how it ended: "completed", "early_stopped", "interrupted" (cooperative
stop, resumable), "aborted" (KeyboardInterrupt) or "failed". A session still
"running" when the run is opened again ended without being recorded and
becomes "crashed". The run's status is the status of its last session, or
"created" before the first session opens.

Event log recovery (`inspect_event_log`, `recover_event_log`). The newline that
ends each JSONL record is its commit marker: `JsonlFileSink` writes record and
newline together, so a crash can leave only a final, unterminated record. That
tail is recoverable only if it is positively identified as such:
- every line before it is a valid, correctly ordered event (else: hard error);
- it contains no newline, is ASCII, and is a prefix of a canonical event
  record: it starts like one ('{"data":{', the first key in sorted order) and a
  JSON scanner finds no syntax error up to its end (it is either cut off, or
  complete but uncommitted);
- at least one committed event precedes it.
Anything else, including an empty line, is malformed and stays a hard error.
Recovery is never automatic: `recover_event_log` first preserves the original
bytes as `events.jsonl.damaged-<first 16 hex of their SHA-256>` (deterministic;
an existing copy must be identical), then atomically replaces `events.jsonl` by
its committed prefix, byte for byte. No committed event is changed, no event
is invented: the crashed session simply has no terminal event, which the event
contract allows, and the next session continues its `seq`.
"""

import dataclasses
import hashlib
import json
import math
import os
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from os import PathLike
from pathlib import Path
from typing import Any, Final

from nnlab.training.checkpoint import CHECKPOINT_DIR, Checkpoint, atomic_write
from nnlab.training.config import RunConfig
from nnlab.training.errors import CheckpointError, ConfigError, TrainingError
from nnlab.training.events import (
    Event,
    EventError,
    EventType,
    check_order,
    format_timestamp,
    parse_timestamp,
    read_events,
    redact_paths,
)
from nnlab.training.seeding import RandomStreams

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: no advisory lock
    fcntl = None  # type: ignore[assignment]

MANIFEST_FORMAT: Final = "nnlab-run-manifest"
MANIFEST_SCHEMA_VERSION: Final = 1
MANIFEST_NAME: Final = "manifest.json"
EVENTS_NAME: Final = "events.jsonl"
LOCK_NAME: Final = ".lock"
DAMAGED_MARKER: Final = ".damaged-"
RUN_STATUSES: Final = ("created", "running", "completed", "early_stopped", "interrupted",
                       "aborted", "failed", "crashed")
SESSION_STATUSES: Final = ("running", "completed", "early_stopped", "interrupted", "aborted",
                           "failed", "crashed")
SESSION_END_STATUSES: Final = ("completed", "early_stopped", "interrupted", "aborted", "failed")
MAX_MESSAGE: Final = 2000

_RUN_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_FINGERPRINT: Final = re.compile(r"sha256:[0-9a-f]{64}")
_RECORD_START: Final = b'{"data":{'
_TOP_KEYS: Final = frozenset({
    "format", "schema_version", "run_id", "created", "updated", "status", "config",
    "config_hash", "trajectory_hash", "config_redactions", "seeds", "dataset", "backend",
    "environment", "checkpoints", "last_checkpoint_epoch", "epochs_completed", "best_epoch",
    "best_value", "sessions",
})
_SESSION_KEYS: Final = frozenset({
    "session", "started", "ended", "status", "from_epoch", "epochs_completed", "config_hash",
    "changed_settings", "environment_differences", "bit_exact_basis", "event_log_recovery",
    "reconstructed", "outcome",
})
_RECOVERY_KEYS: Final = frozenset({"preserved_as", "original_sha256", "discarded_bytes",
                                   "discarded_record_complete", "committed_events"})
_OUTCOME_KEYS: Final = frozenset({"error_type", "message", "phase", "epoch", "step"})


class RunError(TrainingError):
    """A run directory, manifest or event log is invalid, inconsistent, missing or in use."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id(run_name: str | None, now: datetime, token: str | None = None) -> str:
    """"<UTC yyyymmddThhmmssZ>-<run_name or 'run'>-<6 random hex digits>"."""
    token = secrets.token_hex(3) if token is None else token
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{run_name or 'run'}-{token}"


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _redacted_config(config: RunConfig) -> tuple[dict[str, Any], list[str]]:
    """The configuration as JSON with `checkpoint.root_dir` redacted if it is a private path."""
    data = config.to_dict()
    root = data["checkpoint"]["root_dir"]
    if redact_paths(root) != root:
        data["checkpoint"]["root_dir"] = redact_paths(root)
        return data, ["checkpoint.root_dir"]
    return data, []


def clean_message(text: str) -> str:
    return redact_paths(str(text))[:MAX_MESSAGE]


# --- manifest validation ------------------------------------------------------


def _fail(message: str) -> None:
    raise RunError(f"invalid manifest: {message}")


def _keys(value: Any, keys: frozenset[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{name} must be a JSON object")
    if set(value) != keys:
        _fail(f"{name}: missing {sorted(keys - set(value))}, unknown {sorted(set(value) - keys)}")
    return value


def _is_int(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _check_int(value: Any, name: str, minimum: int = 0, *, optional: bool = False) -> None:
    if not (optional and value is None) and not _is_int(value, minimum):
        _fail(f"{name} must be an integer >= {minimum}{' or null' if optional else ''}")


def _check_time(value: Any, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    try:
        parse_timestamp(value)
    except EventError:
        _fail(f"{name} must be a UTC timestamp")


def _check_strings(value: Any, name: str) -> None:
    """No absolute or user-specific path anywhere, as in event payloads."""
    if isinstance(value, str):
        if redact_paths(value) != value:
            _fail(f"{name} contains a user-specific or absolute path")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_strings(key, f"a key of {name}")
            _check_strings(item, f"{name}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _check_strings(item, f"{name}[{i}]")


def _check_session(entry: Any, number: int, last: bool) -> None:
    name = f"sessions[{number - 1}]"
    entry = _keys(entry, _SESSION_KEYS, name)
    if entry["session"] != number or isinstance(entry["session"], bool):
        _fail(f"{name}.session must be {number}")
    _check_time(entry["started"], f"{name}.started")
    _check_time(entry["ended"], f"{name}.ended", optional=True)
    if entry["status"] not in SESSION_STATUSES:
        _fail(f"{name}.status must be one of {list(SESSION_STATUSES)}")
    if entry["status"] == "running" and not last:
        _fail(f"{name} is still running but a later session exists")
    if (entry["ended"] is None) != (entry["status"] in ("running", "crashed")):
        _fail(f"{name}.ended must be set exactly when the session ended normally")
    _check_int(entry["from_epoch"], f"{name}.from_epoch")
    _check_int(entry["epochs_completed"], f"{name}.epochs_completed", optional=True)
    if entry["epochs_completed"] is not None and entry["epochs_completed"] < entry["from_epoch"]:
        _fail(f"{name}.epochs_completed is before from_epoch")
    if not isinstance(entry["reconstructed"], bool):
        _fail(f"{name}.reconstructed must be true or false")
    if entry["config_hash"] is None:
        if not entry["reconstructed"]:
            _fail(f"{name}.config_hash may only be null for a reconstructed session")
    elif not isinstance(entry["config_hash"], str) or not _FINGERPRINT.fullmatch(entry["config_hash"]):
        _fail(f"{name}.config_hash is not a sha256 hash")
    for key in ("changed_settings", "environment_differences"):
        if not isinstance(entry[key], list) or not all(isinstance(s, str) for s in entry[key]):
            _fail(f"{name}.{key} must be a list of strings")
    if entry["bit_exact_basis"] is not None and not isinstance(entry["bit_exact_basis"], bool):
        _fail(f"{name}.bit_exact_basis must be true, false or null")
    if entry["bit_exact_basis"] is True and entry["environment_differences"]:
        _fail(f"{name} claims a bit-exact basis despite environment differences")
    recovery = entry["event_log_recovery"]
    if recovery is not None:
        _keys(recovery, _RECOVERY_KEYS, f"{name}.event_log_recovery")
        if not (isinstance(recovery["preserved_as"], str)
                and recovery["preserved_as"].startswith(EVENTS_NAME + DAMAGED_MARKER)
                and "/" not in recovery["preserved_as"]):
            _fail(f"{name}.event_log_recovery.preserved_as is not a preserved log name")
        _check_int(recovery["discarded_bytes"], f"{name}.event_log_recovery.discarded_bytes", 1)
        _check_int(recovery["committed_events"], f"{name}.event_log_recovery.committed_events", 1)
        if not isinstance(recovery["discarded_record_complete"], bool):
            _fail(f"{name}.event_log_recovery.discarded_record_complete must be true or false")
    outcome = entry["outcome"]
    if outcome is not None:
        _keys(outcome, _OUTCOME_KEYS, f"{name}.outcome")
        if not isinstance(outcome["error_type"], str) or not isinstance(outcome["message"], str):
            _fail(f"{name}.outcome.error_type and message must be strings")
        if outcome["phase"] not in (None, "train", "validate", "checkpoint"):
            _fail(f"{name}.outcome.phase is not a training phase")
        _check_int(outcome["epoch"], f"{name}.outcome.epoch", optional=True)
        _check_int(outcome["step"], f"{name}.outcome.step", optional=True)


def validate_manifest(data: Any, *, directory_name: str | None = None) -> RunConfig:
    """Check a manifest completely; returns its configuration. Raises RunError."""
    if not isinstance(data, dict):
        _fail("not a JSON object")
    if data.get("format") != MANIFEST_FORMAT:
        _fail(f"not an {MANIFEST_FORMAT} file")
    version = data.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION or isinstance(version, bool):
        _fail(f"schema_version {version!r} is not supported; this version reads "
              f"{MANIFEST_SCHEMA_VERSION}")
    _keys(data, _TOP_KEYS, "manifest")
    _check_strings(data, "manifest")
    if not isinstance(data["run_id"], str) or not _RUN_ID.fullmatch(data["run_id"]):
        _fail("run_id is not a valid run id")
    if directory_name is not None and data["run_id"] != directory_name:
        _fail(f"run_id {data['run_id']!r} does not match the directory name {directory_name!r}")
    _check_time(data["created"], "created")
    _check_time(data["updated"], "updated")
    if data["status"] not in RUN_STATUSES:
        _fail(f"status must be one of {list(RUN_STATUSES)}")

    redactions = data["config_redactions"]
    if redactions not in ([], ["checkpoint.root_dir"]):
        _fail("config_redactions must be [] or ['checkpoint.root_dir']")
    try:
        config = RunConfig.from_dict(data["config"])
    except (ConfigError, TypeError) as error:
        _fail(f"the configuration is invalid: {error}")
    if data["trajectory_hash"] != config.trajectory_hash():
        _fail("trajectory_hash does not match the configuration")
    if not isinstance(data["config_hash"], str) or not _FINGERPRINT.fullmatch(data["config_hash"]):
        _fail("config_hash is not a sha256 hash")
    if not redactions and data["config_hash"] != config.config_hash():
        _fail("config_hash does not match the configuration")
    if _canonical(data["seeds"]) != _canonical(RandomStreams.from_config(config).describe()):
        _fail("seeds do not match the configuration")

    dataset = _keys(data["dataset"], frozenset({"fingerprint", "sizes", "provenance"}), "dataset")
    if not isinstance(dataset["fingerprint"], str) or not _FINGERPRINT.fullmatch(dataset["fingerprint"]):
        _fail("dataset.fingerprint is not a sha256 hash")
    sizes = _keys(dataset["sizes"], frozenset({"train", "val", "test"}), "dataset.sizes")
    for split, size in sizes.items():
        _check_int(size, f"dataset.sizes.{split}", 1)
    for key in ("provenance",):
        if not isinstance(dataset[key], dict):
            _fail(f"dataset.{key} must be a JSON object")
    for key in ("backend", "environment"):
        if not isinstance(data[key], dict):
            _fail(f"{key} must be a JSON object")

    checkpoints = _keys(data["checkpoints"], frozenset({"latest", "best"}), "checkpoints")
    epochs = []
    for kind, ref in checkpoints.items():
        if ref is None:
            continue
        ref = _keys(ref, frozenset({"path", "epoch"}), f"checkpoints.{kind}")
        if ref["path"] != f"{CHECKPOINT_DIR}/{kind}.npz":
            _fail(f"checkpoints.{kind}.path must be {CHECKPOINT_DIR}/{kind}.npz")
        _check_int(ref["epoch"], f"checkpoints.{kind}.epoch", 1)
        epochs.append(ref["epoch"])
    if data["last_checkpoint_epoch"] != (max(epochs) if epochs else None):
        _fail("last_checkpoint_epoch must be the newest epoch in checkpoints")
    _check_int(data["epochs_completed"], "epochs_completed")
    _check_int(data["best_epoch"], "best_epoch", 1, optional=True)
    best_value = data["best_value"]
    if (data["best_epoch"] is None) != (best_value is None) or (
        best_value is not None and (isinstance(best_value, bool) or not isinstance(best_value, (int, float))
                                    or not math.isfinite(best_value))):
        _fail("best_value must be a finite number exactly when best_epoch is set")

    sessions = data["sessions"]
    if not isinstance(sessions, list):
        _fail("sessions must be a list")
    for number, entry in enumerate(sessions, start=1):
        _check_session(entry, number, number == len(sessions))
    expected = sessions[-1]["status"] if sessions else "created"
    if data["status"] != expected:
        _fail(f"status {data['status']!r} must be the last session's status ({expected!r})")
    return config


# --- event log inspection and recovery -------------------------------------------


def _json_prefix(text: str) -> str:
    """"complete", "incomplete" or "invalid": whether `text` is, could become or can never be JSON.

    Strict canonical form: no whitespace outside strings.
    """
    number_full = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
    number_prefix = re.compile(
        r"-?(?:(?:0|[1-9]\d*)(?:\.(?:\d+(?:[eE][+-]?\d*)?)?|[eE][+-]?\d*)?)?")
    stack: list[str] = []  # "{" or "["
    state = "value"  # value | key_or_end | key | colon | comma_or_end | value_or_end | done
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if state == "done":
            return "invalid"
        if state in ("value", "value_or_end"):
            if state == "value_or_end" and c == "]":
                stack.pop()
                i += 1
                state = "comma_or_end" if stack else "done"
                continue
            if c == "{":
                stack.append("{")
                state, i = "key_or_end", i + 1
                continue
            if c == "[":
                stack.append("[")
                state, i = "value_or_end", i + 1
                continue
            if c == '"':
                end = _scan_string(text, i)
                if end is None:
                    return "incomplete"
                if end < 0:
                    return "invalid"
                i, state = end, "comma_or_end" if stack else "done"
                continue
            if c in "-0123456789":
                match = re.match(r"[-+0-9.eE]+", text[i:])
                token = match.group()
                if i + len(token) == n:
                    return "incomplete" if number_prefix.fullmatch(token) else "invalid"
                if not number_full.fullmatch(token):
                    return "invalid"
                i, state = i + len(token), "comma_or_end" if stack else "done"
                continue
            for literal in ("true", "false", "null"):
                piece = text[i:i + len(literal)]
                if literal.startswith(piece) and c == literal[0]:
                    if len(piece) < len(literal):
                        return "incomplete" if i + len(piece) == n else "invalid"
                    i, state = i + len(literal), "comma_or_end" if stack else "done"
                    break
            else:
                return "invalid"
            continue
        if state in ("key_or_end", "key"):
            if state == "key_or_end" and c == "}":
                stack.pop()
                i += 1
                state = "comma_or_end" if stack else "done"
                continue
            if c != '"':
                return "invalid"
            end = _scan_string(text, i)
            if end is None:
                return "incomplete"
            if end < 0:
                return "invalid"
            i, state = end, "colon"
            continue
        if state == "colon":
            if c != ":":
                return "invalid"
            i, state = i + 1, "value"
            continue
        if state == "comma_or_end":
            if c == ",":
                i, state = i + 1, "key" if stack[-1] == "{" else "value"
                continue
            if c == ("}" if stack[-1] == "{" else "]"):
                stack.pop()
                i += 1
                state = "comma_or_end" if stack else "done"
                continue
            return "invalid"
    return "complete" if state == "done" else "incomplete"


def _scan_string(text: str, start: int) -> int | None:
    """Index after the string starting at `start`; None if cut off, -1 if invalid."""
    i, n = start + 1, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            return i + 1
        if c == "\\":
            if i + 1 == n:
                return None
            escape = text[i + 1]
            if escape in '"\\/bfnrt':
                i += 2
                continue
            if escape == "u":
                digits = text[i + 2:i + 6]
                if not re.fullmatch(r"[0-9a-fA-F]*", digits):
                    return -1
                if len(digits) < 4:
                    return None
                i += 6
                continue
            return -1
        if not " " <= c <= "~":  # canonical JSON is printable ASCII
            return -1
        i += 1
    return None


@dataclasses.dataclass(frozen=True)
class EventLogState:
    """The committed events of a log and what follows the last newline.

    `trailing` is "none" or "uncommitted" (a positively identified unfinished
    record); `trailing_complete` tells whether that record was complete JSON
    that only lacked its newline.
    """

    events: tuple[Event, ...]
    committed_bytes: int
    trailing: str
    trailing_bytes: int
    trailing_complete: bool


def inspect_event_log(path: str | PathLike[str]) -> EventLogState:
    """Validate a log strictly and classify its tail. Reads only. Raises EventError/RunError."""
    path = Path(path)
    try:
        content = path.read_bytes()
    except OSError as error:
        raise RunError(f"could not read {EVENTS_NAME}: {error.strerror}") from None
    cut = content.rfind(b"\n") + 1
    committed, tail = content[:cut], content[cut:]
    events: list[Event] = []
    for number, line in enumerate(committed.split(b"\n")[:-1], start=1):
        try:
            event = Event.from_json(line.decode("utf-8"))
            check_order(events[-1] if events else None, event)
        except UnicodeDecodeError:
            raise EventError(f"line {number}: not valid UTF-8") from None
        except EventError as error:
            raise EventError(f"line {number}: {error}") from None
        events.append(event)
    if not tail:
        return EventLogState(tuple(events), len(committed), "none", 0, False)
    line = len(events) + 1
    try:
        text = tail.decode("ascii")
    except UnicodeDecodeError:
        raise EventError(f"line {line}: the unterminated last line is not ASCII, so it is not an "
                         "unfinished event record; refusing to treat it as recoverable") from None
    prefix = min(len(tail), len(_RECORD_START))
    shape = _json_prefix(text)
    if tail[:prefix] != _RECORD_START[:prefix] or shape == "invalid":
        raise EventError(f"line {line}: the unterminated last line is malformed, not an "
                         "unfinished event record; refusing to treat it as recoverable")
    if not events:
        raise EventError("the log holds no committed event before its unfinished last record")
    return EventLogState(tuple(events), len(committed), "uncommitted", len(tail),
                         shape == "complete")


@dataclasses.dataclass(frozen=True)
class RecoveryReport:
    preserved_as: str
    original_sha256: str
    discarded_bytes: int
    discarded_record_complete: bool
    committed_events: int

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def recover_event_log(path: str | PathLike[str]) -> RecoveryReport | None:
    """Drop an identified unfinished last record, after preserving the original file.

    Returns None if the log has nothing to recover. See the module docstring.
    """
    path = Path(path)
    state = inspect_event_log(path)
    if state.trailing == "none":
        return None
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    preserved = path.with_name(f"{path.name}{DAMAGED_MARKER}{digest[:16]}")
    committed = original[:state.committed_bytes]
    try:
        if preserved.exists():
            if preserved.read_bytes() != original:
                raise RunError(f"{preserved.name} exists with different content; not overwriting it")
        else:
            atomic_write(preserved, original, verify=lambda p: _same_bytes(p, original))

        def verify(temporary: Path) -> None:
            _same_bytes(temporary, committed)
            if len(read_events(temporary)) != len(state.events):
                raise RunError("the recovered log does not hold the committed events")

        if path.read_bytes() != original:
            raise RunError(f"{EVENTS_NAME} changed during recovery")
        atomic_write(path, committed, verify=verify)
    except CheckpointError as error:
        raise RunError(f"event log recovery failed: {error}") from error
    return RecoveryReport(preserved.name, digest, state.trailing_bytes, state.trailing_complete,
                          len(state.events))


def _same_bytes(path: Path, expected: bytes) -> None:
    if path.read_bytes() != expected:
        raise RunError(f"{path.name} does not hold the expected bytes")


# --- the run directory ------------------------------------------------------------


def _lock(directory: Path) -> int | None:
    if fcntl is None:  # pragma: no cover
        return None
    fd = os.open(directory / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise RunError("the run is in use by another process") from None
    return fd


class RunDirectory:
    """One run on disk. Holds the advisory lock until `close()`. Not thread-safe.

    The in-memory manifest changes only after the new version is published.
    """

    def __init__(self, path: Path, manifest: dict[str, Any], lock: int | None,
                 clock: Callable[[], datetime]) -> None:
        self.path = path
        self._manifest = manifest
        self._lock = lock
        self._clock = clock
        self._pending: dict[str, Any] | None = None
        self.session_open = False

    # --- creation and opening ---

    @classmethod
    def create(cls, root: str | PathLike[str], *, config: RunConfig, dataset: Any,
               backend_description: Mapping[str, Any], environment: Mapping[str, Any],
               clock: Callable[[], datetime] = utc_now, token: str | None = None) -> "RunDirectory":
        """Create `<root>/<new run id>` (never an existing directory) and its first manifest."""
        root = Path(root)
        now = clock()
        run_id = new_run_id(config.run_name, now, token)
        try:
            root.mkdir(parents=True, exist_ok=True)
            path = root / run_id
            path.mkdir()
        except FileExistsError:
            raise RunError(f"run directory {run_id} already exists") from None
        except OSError as error:
            raise RunError(f"could not create the run directory: {error.strerror}") from None
        lock = _lock(path)
        config_data, redactions = _redacted_config(config)
        stamp = format_timestamp(now)
        manifest = {
            "format": MANIFEST_FORMAT, "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": run_id, "created": stamp, "updated": stamp, "status": "created",
            "config": config_data, "config_hash": config.config_hash(),
            "trajectory_hash": config.trajectory_hash(), "config_redactions": redactions,
            "seeds": RandomStreams.from_config(config).describe(),
            "dataset": {
                "fingerprint": dataset.fingerprint,
                "sizes": {"train": len(dataset.train), "val": len(dataset.val),
                          "test": len(dataset.test)},
                "provenance": dataset.provenance,
            },
            "backend": json.loads(_canonical(dict(backend_description))),
            "environment": json.loads(_canonical(dict(environment))),
            "checkpoints": {"latest": None, "best": None}, "last_checkpoint_epoch": None,
            "epochs_completed": 0, "best_epoch": None, "best_value": None, "sessions": [],
        }
        run = cls(path, {}, lock, clock)
        try:
            run._publish(manifest)
        except BaseException:
            run.close()
            raise
        return run

    @classmethod
    def open(cls, path: str | PathLike[str], *,
             clock: Callable[[], datetime] = utc_now) -> "RunDirectory":
        """Open an existing run: lock it and validate its manifest."""
        path = Path(path)
        if not (path / MANIFEST_NAME).is_file():
            raise RunError("not a run directory: it has no manifest.json")
        lock = _lock(path)
        try:
            try:
                manifest = json.loads((path / MANIFEST_NAME).read_bytes().decode("utf-8"),
                                      parse_constant=_reject_constant)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                raise RunError(f"manifest.json could not be read: {type(error).__name__}") from None
            validate_manifest(manifest, directory_name=path.name)
        except BaseException:
            if lock is not None:
                os.close(lock)
            raise
        return cls(path, manifest, lock, clock)

    def close(self) -> None:
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    def __enter__(self) -> "RunDirectory":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --- access ---

    @property
    def run_id(self) -> str:
        return self._manifest["run_id"]

    @property
    def manifest(self) -> dict[str, Any]:
        """A copy of the current manifest."""
        return json.loads(json.dumps(self._manifest))

    @property
    def events_path(self) -> Path:
        return self.path / EVENTS_NAME

    @property
    def checkpoint_path(self) -> Path:
        return self.path / CHECKPOINT_DIR / "latest.npz"

    # --- writing ---

    def _publish(self, manifest: dict[str, Any]) -> None:
        manifest["updated"] = format_timestamp(self._clock())
        validate_manifest(manifest, directory_name=self.path.name)
        data = (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True,
                           allow_nan=False) + "\n").encode("ascii")

        def verify(temporary: Path) -> None:
            validate_manifest(json.loads(temporary.read_bytes()), directory_name=self.path.name)

        try:
            atomic_write(self.path / MANIFEST_NAME, data, verify=verify)
        except CheckpointError as error:
            raise RunError(f"the manifest could not be written: {error}") from error
        self._manifest = manifest

    def _update(self, change: Callable[[dict[str, Any]], None]) -> None:
        manifest = self.manifest
        change(manifest)
        self._publish(manifest)

    # --- session lifecycle ---

    def prepare_session(self, *, config: RunConfig, from_epoch: int,
                        changed_settings: Sequence[str] = (),
                        environment_differences: Sequence[str] | None = None,
                        recovery: RecoveryReport | None = None) -> None:
        """Describe the next session; it is recorded when its opening event is written."""
        self._pending = {
            "config": config, "from_epoch": from_epoch,
            "changed_settings": list(changed_settings),
            "environment_differences": list(environment_differences or ()),
            "bit_exact_basis": None if environment_differences is None
            else not environment_differences,
            "event_log_recovery": None if recovery is None else recovery.to_json(),
        }

    def session_opened(self, event: Event) -> None:
        if self._pending is None:
            raise RunError("a session opened without prepare_session()")
        pending = self._pending
        config: RunConfig = pending["config"]

        def change(manifest: dict[str, Any]) -> None:
            if len(manifest["sessions"]) != event.session - 1:
                raise RunError(f"session {event.session} does not follow the manifest's "
                               f"{len(manifest['sessions'])} session(s)")
            config_data, redactions = _redacted_config(config)
            manifest.update(config=config_data, config_hash=config.config_hash(),
                            config_redactions=redactions, status="running")
            manifest["sessions"].append({
                "session": event.session, "started": event.time, "ended": None,
                "status": "running", "from_epoch": pending["from_epoch"], "epochs_completed": None,
                "config_hash": config.config_hash(),
                "changed_settings": pending["changed_settings"],
                "environment_differences": pending["environment_differences"],
                "bit_exact_basis": pending["bit_exact_basis"],
                "event_log_recovery": pending["event_log_recovery"],
                "reconstructed": False, "outcome": None,
            })

        self._update(change)
        self._pending = None
        self.session_open = True

    def checkpoint_saved(self, kind: str, epoch: int, path: str) -> None:
        def change(manifest: dict[str, Any]) -> None:
            manifest["checkpoints"][kind] = {"path": path, "epoch": epoch}
            manifest["last_checkpoint_epoch"] = max(
                ref["epoch"] for ref in manifest["checkpoints"].values() if ref is not None)

        self._update(change)

    def end_session(self, *, status: str, epochs_completed: int | None,
                    best_epoch: int | None = None, best_value: float | None = None,
                    outcome: Mapping[str, Any] | None = None) -> None:
        """Record how the open session ended. `epochs_completed` None keeps the last known value."""
        if status not in SESSION_END_STATUSES:
            raise RunError(f"a session cannot end as {status!r}")
        if not self.session_open:
            raise RunError("no session is open")

        def change(manifest: dict[str, Any]) -> None:
            session = manifest["sessions"][-1]
            session.update(status=status, ended=format_timestamp(self._clock()),
                           epochs_completed=epochs_completed,
                           outcome=None if outcome is None else dict(outcome))
            manifest["status"] = status
            if epochs_completed is not None:
                manifest["epochs_completed"] = epochs_completed
                manifest["best_epoch"], manifest["best_value"] = best_epoch, best_value

        self._update(change)
        self.session_open = False

    # --- reopening ---

    def check_consistency(self, checkpoint: Checkpoint | None, events: Sequence[Event]) -> None:
        """Manifest, event log and latest checkpoint must describe the same run.

        The manifest and the log may each lag by one record after a crash.
        """
        manifest = self._manifest
        if not events:
            raise RunError("the event log holds no events")
        if events[0].type != EventType.RUN_STARTED or events[-1].run_id != self.run_id:
            raise RunError("the event log does not belong to this run")
        log_sessions, recorded = events[-1].session, len(manifest["sessions"])
        if log_sessions - recorded not in (0, 1):
            raise RunError(f"the manifest records {recorded} session(s), the event log "
                           f"{log_sessions}")
        started = events[0].data
        if started["dataset"]["fingerprint"] != manifest["dataset"]["fingerprint"]:
            raise RunError("the event log and the manifest disagree on the dataset fingerprint")
        logged = [e.data["epoch"] for e in events
                  if e.type == EventType.CHECKPOINT_SAVED and e.data["kind"] == "latest"]
        listed = manifest["checkpoints"]["latest"]
        if checkpoint is None:
            if logged or listed is not None:
                raise RunError("checkpoints/latest.npz is missing although the run recorded it")
            return
        if checkpoint.run_id != self.run_id:
            raise RunError(f"the checkpoint belongs to run {checkpoint.run_id!r}")
        if checkpoint.trajectory_hash != manifest["trajectory_hash"]:
            raise RunError("the checkpoint and the manifest disagree on trajectory_hash")
        if checkpoint.dataset_fingerprint != manifest["dataset"]["fingerprint"]:
            raise RunError("the checkpoint and the manifest disagree on the dataset fingerprint")
        last_logged = logged[-1] if logged else 0
        if not last_logged <= checkpoint.epochs_completed <= last_logged + 1:
            raise RunError(f"latest.npz holds epoch {checkpoint.epochs_completed}, but the event "
                           f"log last recorded epoch {last_logged}")
        if listed is not None and listed["epoch"] > checkpoint.epochs_completed:
            raise RunError(f"the manifest lists latest at epoch {listed['epoch']}, the file holds "
                           f"epoch {checkpoint.epochs_completed}")

    def reconcile(self, events: Sequence[Event], checkpoint: Checkpoint | None) -> list[str]:
        """Record what a crash left unrecorded; returns a description of every change.

        A session still "running" becomes "crashed"; a session present only in
        the event log is added as "crashed" and marked reconstructed; a newer
        latest checkpoint than the manifest lists is recorded. Nothing is invented
        beyond what the log and the checkpoint show.
        """
        notes: list[str] = []

        def change(manifest: dict[str, Any]) -> None:
            for session in manifest["sessions"]:
                if session["status"] == "running":
                    session["status"] = "crashed"
                    notes.append(f"session {session['session']} ended without being recorded: "
                                 "marked crashed")
            if events and events[-1].session > len(manifest["sessions"]):
                opening = next(e for e in events if e.session == events[-1].session)
                from_epoch = opening.data["from_epoch"] if opening.type == EventType.RUN_RESUMED else 0
                manifest["sessions"].append({
                    "session": opening.session, "started": opening.time, "ended": None,
                    "status": "crashed", "from_epoch": from_epoch, "epochs_completed": None,
                    "config_hash": None, "changed_settings": [], "environment_differences": [],
                    "bit_exact_basis": None, "event_log_recovery": None, "reconstructed": True,
                    "outcome": None,
                })
                notes.append(f"session {opening.session} is in the event log only: added as "
                             "crashed (reconstructed)")
            listed = manifest["checkpoints"]["latest"]
            if checkpoint is not None and (listed is None or listed["epoch"] < checkpoint.epochs_completed):
                manifest["checkpoints"]["latest"] = {"path": f"{CHECKPOINT_DIR}/latest.npz",
                                                     "epoch": checkpoint.epochs_completed}
                manifest["last_checkpoint_epoch"] = max(
                    ref["epoch"] for ref in manifest["checkpoints"].values() if ref is not None)
                notes.append(f"latest checkpoint at epoch {checkpoint.epochs_completed} was not "
                             "in the manifest: recorded")
            if manifest["sessions"]:
                manifest["status"] = manifest["sessions"][-1]["status"]

        manifest = self.manifest
        change(manifest)
        if notes:
            self._publish(manifest)
        return notes


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


class ManifestSink:
    """An event sink that keeps the manifest in step with the event log.

    Place it after the JSONL sink, so an event is logged before the manifest
    mentions it. A failed manifest write fails the run like any sink failure.
    """

    def __init__(self, run: RunDirectory) -> None:
        self._run = run

    def write(self, event: Event) -> None:
        if event.type in (EventType.RUN_STARTED, EventType.RUN_RESUMED):
            self._run.session_opened(event)
        elif event.type == EventType.CHECKPOINT_SAVED:
            data = event.data
            self._run.checkpoint_saved(data["kind"], data["epoch"], data["path"])

    def close(self) -> None:
        pass


__all__ = [
    "EVENTS_NAME", "EventLogState", "MANIFEST_NAME", "ManifestSink", "RecoveryReport", "RunDirectory",
    "RunError", "clean_message", "inspect_event_log", "new_run_id", "recover_event_log",
    "utc_now", "validate_manifest",
]
