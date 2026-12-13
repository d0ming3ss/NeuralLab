"""Typed run events, sequencing, and the JSONL event log.

One event is one JSON object:

    {"schema":1, "run_id":"...", "session":1, "seq":57,
     "time":"2026-12-11T10:15:03.412Z", "elapsed_s":3.118,
     "type":"batch_completed", "data":{...}}

- `schema` is EVENT_SCHEMA_VERSION. Reading is strict: another version, an
  unknown type, or an unknown or missing key is an error, so any change to a
  payload's keys needs a new version.
- `session` counts from 1; each resume of a run starts the next session.
- `seq` counts from 1 and increases strictly over the whole run, across
  sessions. It never depends on the wall clock.
- `time` is UTC with millisecond precision and a "Z" suffix. `elapsed_s` is
  measured with a monotonic clock from the start of the session.
- A session opens with `run_started` (session 1) or `run_resumed` (later
  sessions) and has at most one terminal event, after which it is closed. A
  crashed session has none.

Payloads hold JSON values only (null, bool, 64-bit int, finite float, str,
list, object with str keys). Unknown objects are rejected, never turned into
strings. Strings that look like user-specific absolute paths are rejected;
`redact_paths` cleans free text such as error messages first. That guard covers
paths only: it cannot recognise secrets or names, so callers must not put them
in a payload.

JSONL log: one canonical JSON object per line (sorted keys, no whitespace,
ASCII, hence UTF-8), each ending in a newline. Reading fails on the first
malformed, truncated or out-of-order line and never skips one. Writing appends
only. Each record is handed to the operating system before `write` returns, so
it survives a crash of this process; there is no fsync, so it may be lost on
power failure. There is no file locking: use one writer per log.

This module uses only the standard library and `nnlab.training.errors`.
"""

import dataclasses
import enum
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from numbers import Integral, Real
from os import PathLike
from typing import Any, Final, Protocol, TextIO

from nnlab.training.errors import TrainingError

EVENT_SCHEMA_VERSION: Final = 1


class EventError(TrainingError, ValueError):
    """An event, payload or event log does not satisfy the schema."""


class EventIOError(TrainingError, OSError):
    """The event log could not be opened, read or written."""


class EventType(enum.StrEnum):
    RUN_STARTED = "run_started"
    RUN_RESUMED = "run_resumed"
    EPOCH_STARTED = "epoch_started"
    BATCH_COMPLETED = "batch_completed"
    VALIDATION_COMPLETED = "validation_completed"
    EPOCH_COMPLETED = "epoch_completed"
    CHECKPOINT_SAVED = "checkpoint_saved"
    EARLY_STOPPING_TRIGGERED = "early_stopping_triggered"
    TRAINING_COMPLETED = "training_completed"
    TRAINING_INTERRUPTED = "training_interrupted"
    TRAINING_FAILED = "training_failed"


TERMINAL_TYPES: Final = frozenset(
    {EventType.TRAINING_COMPLETED, EventType.TRAINING_INTERRUPTED, EventType.TRAINING_FAILED}
)

_INT_MIN: Final = -(2**63)
_INT_MAX: Final = 2**63 - 1
_MAX_DEPTH: Final = 32
_RUN_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_TIMESTAMP: Final = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", re.ASCII)
_FINGERPRINT: Final = re.compile(r"sha256:[0-9a-f]{64}")
# Home, temporary and volume paths anywhere in a string, any string that starts as
# an absolute path, file URLs and Windows drive paths. Paths may contain spaces and
# apostrophes, so a match runs to a closing quote (one followed by a space,
# punctuation or the end) or to the end of the line.
_USER_PATH: Final = re.compile(
    r"(?:\A(?=/[^/\s])"
    r"|file://"
    r"|(?<![\w.-])(?:/(?:Users|home|root|Volumes|private|tmp|var/folders)/|~(?:[A-Za-z_][\w.-]*)?/)"
    r"|(?<![A-Za-z0-9])[A-Za-z]:\\)"
    r"""(?:(?!['"](?:[\s,.:;)\]}]|$))[^\n])*""",
    re.MULTILINE,
)


def redact_paths(text: str) -> str:
    """Replace user-specific absolute paths in `text` with "<path>"."""
    return _USER_PATH.sub("<path>", text)


# --- timestamps -----------------------------------------------------------


def format_timestamp(moment: datetime) -> str:
    """UTC "YYYY-MM-DDTHH:MM:SS.mmmZ" of a timezone-aware datetime (microseconds truncated)."""
    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        raise EventError(f"time must be a timezone-aware datetime, got {moment!r}")
    utc = moment.astimezone(timezone.utc)
    return utc.replace(tzinfo=None).isoformat(timespec="milliseconds") + "Z"


def parse_timestamp(text: str) -> datetime:
    """The aware UTC datetime of a string in the format of `format_timestamp`."""
    if not isinstance(text, str) or not _TIMESTAMP.fullmatch(text):
        raise EventError(f"time must look like 2026-01-31T23:59:59.999Z, got {text!r}")
    try:
        return datetime.fromisoformat(text[:-1] + "+00:00")
    except ValueError as error:
        raise EventError(f"time {text!r} is not a valid date: {error}") from None


# --- value checks ---------------------------------------------------------

Check = Callable[[Any, str], Any]


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise EventError(f"{name} must be a string, got {type(value).__name__}")
    value = str.__str__(value)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise EventError(f"{name} is not valid Unicode") from None
    # The value is deliberately not echoed: it is what must not be recorded.
    if _USER_PATH.search(value):
        raise EventError(f"{name} contains a user-specific or absolute path")
    return value


def _text(value: Any, name: str) -> str:
    value = _string(value, name)
    if not value:
        raise EventError(f"{name} must not be empty")
    return value


def _integer(minimum: int) -> Check:
    def check(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise EventError(f"{name} must be an integer, got {type(value).__name__}")
        value = int(value)
        if not minimum <= value <= _INT_MAX:
            raise EventError(f"{name} must be in [{minimum}, {_INT_MAX}], got {value}")
        return value

    return check


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise EventError(f"{name} must be a number, got {type(value).__name__}")
    try:
        value = float(value)
    except OverflowError:
        raise EventError(f"{name} is too large for a float64") from None
    if not math.isfinite(value):
        raise EventError(f"{name} must be finite, got {value}")
    return value


def _duration(value: Any, name: str) -> float:
    value = _number(value, name)
    if value < 0:
        raise EventError(f"{name} must be >= 0, got {value}")
    return value


def _positive(value: Any, name: str) -> float:
    value = _number(value, name)
    if value <= 0:
        raise EventError(f"{name} must be > 0, got {value}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise EventError(f"{name} must be true or false, got {type(value).__name__}")
    return value


def _optional(check: Check) -> Check:
    return lambda value, name: None if value is None else check(value, name)


def _choice(*choices: str) -> Check:
    def check(value: Any, name: str) -> str:
        if not isinstance(value, str) or value not in choices:
            raise EventError(f"{name} must be one of {list(choices)}, got {value!r}")
        return str.__str__(value)

    return check


def _json_value(value: Any, name: str, depth: int = 0) -> Any:
    """A plain JSON copy of `value`, rejecting anything JSON cannot hold exactly."""
    if depth > _MAX_DEPTH:
        raise EventError(f"{name} is nested more than {_MAX_DEPTH} levels deep (or is cyclic)")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _string(value, name)
    if isinstance(value, Integral):
        return _integer(_INT_MIN)(value, name)
    if isinstance(value, Real):
        return _number(value, name)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise EventError(f"{name} has a non-string key of type {type(key).__name__}")
            key = _string(key, f"a key of {name}")
            result[key] = _json_value(item, f"{name}.{key}", depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{name}[{i}]", depth + 1) for i, item in enumerate(value)]
    raise EventError(f"{name} holds a {type(value).__name__}, which is not a JSON value")


def _object(value: Any, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise EventError(f"{name} must be an object, got {type(value).__name__}")
    return _json_value(value, name)


def _fields(value: Any, name: str, schema: Mapping[str, Check]) -> dict:
    """An object with exactly the keys of `schema`, each passing its check."""
    if not isinstance(value, Mapping):
        raise EventError(f"{name} must be an object, got {type(value).__name__}")
    missing = sorted(set(schema) - set(value))
    unknown = sorted(repr(k) for k in value if k not in schema)
    if missing or unknown:
        raise EventError(f"{name}: missing key(s) {missing}, unknown key(s) {unknown}")
    return {key: check(value[key], f"{name}.{key}") for key, check in schema.items()}


def _nested(schema: Mapping[str, Check]) -> Check:
    return lambda value, name: _fields(value, name, schema)


def _names(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise EventError(f"{name} must be a list, got {type(value).__name__}")
    return [_text(item, f"{name}[{i}]") for i, item in enumerate(value)]


def _relative_path(value: Any, name: str) -> str:
    """A path inside the run directory, with "/" separators."""
    value = _text(value, name)
    if value.startswith(("/", "~")) or "\\" in value or ".." in value.split("/"):
        raise EventError(f"{name} must be a path relative to the run directory")
    return value


def _fingerprint(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _FINGERPRINT.fullmatch(value):
        raise EventError(f"{name} must be 'sha256:' and 64 hex digits")
    return str.__str__(value)


# --- payload schemas ------------------------------------------------------

_COUNT = _integer(0)
_ORDINAL = _integer(1)

PAYLOAD_SCHEMAS: Final[Mapping[EventType, Mapping[str, Check]]] = {
    EventType.RUN_STARTED: {
        "config": _object,
        "seeds": _object,
        "environment": _object,
        "dataset": _nested({
            "fingerprint": _fingerprint,
            "sizes": _nested({"train": _ORDINAL, "val": _ORDINAL, "test": _ORDINAL}),
        }),
        "backend": _object,
    },
    EventType.RUN_RESUMED: {"from_epoch": _COUNT, "checkpoint": _relative_path},
    EventType.EPOCH_STARTED: {"epoch": _ORDINAL, "num_batches": _ORDINAL},
    EventType.BATCH_COMPLETED: {
        "epoch": _ORDINAL,
        "batch": _ORDINAL,
        "step": _ORDINAL,
        "size": _ORDINAL,
        "loss": _number,
        "correct": _COUNT,
        "accuracy": _number,
        "learning_rate": _positive,
        "samples_seen": _ORDINAL,
    },
    # The keys of `metrics.EvalMetrics`, plus the model-selection outcome.
    EventType.VALIDATION_COMPLETED: {
        "split": _choice("val"),
        "epoch": _COUNT,
        "loss": _number,
        "correct": _COUNT,
        "samples": _ORDINAL,
        "duration_s": _duration,
        "accuracy": _number,
        "improved": _boolean,
        "best_epoch": _optional(_ORDINAL),
        "best_value": _optional(_number),
        "bad_rounds": _COUNT,
    },
    # The keys of `metrics.EpochMetrics`.
    EventType.EPOCH_COMPLETED: {
        "epoch": _ORDINAL,
        "loss": _number,
        "correct": _COUNT,
        "samples": _ORDINAL,
        "batches": _ORDINAL,
        "duration_s": _duration,
        "learning_rate": _positive,
        "accuracy": _number,
        "samples_per_s": _optional(_duration),
    },
    EventType.CHECKPOINT_SAVED: {
        "kind": _choice("latest", "best"),
        "epoch": _ORDINAL,
        "path": _relative_path,
        "bytes": _ORDINAL,
        "duration_s": _duration,
    },
    EventType.EARLY_STOPPING_TRIGGERED: {
        "epoch": _ORDINAL,
        "best_epoch": _ORDINAL,
        "best_value": _number,
        "patience": _ORDINAL,
    },
    EventType.TRAINING_COMPLETED: {
        "status": _choice("completed", "early_stopped"),
        "epochs_completed": _COUNT,
        "best_epoch": _optional(_ORDINAL),
        "best_value": _optional(_number),
        "total_duration_s": _duration,
    },
    EventType.TRAINING_INTERRUPTED: {
        "epoch": _COUNT,
        "step": _COUNT,
        "last_checkpoint_epoch": _optional(_ORDINAL),
        "abort": _boolean,
    },
    EventType.TRAINING_FAILED: {
        "error_type": _text,
        "message": _string,
        "phase": _choice("train", "validate", "checkpoint"),
        "quantity": _optional(_text),
        "names": _names,
        "epoch": _COUNT,
        "step": _COUNT,
        "last_checkpoint_epoch": _optional(_ORDINAL),
    },
}


def _validate_payload(kind: EventType, data: Any) -> dict:
    result = _fields(data, "data", PAYLOAD_SCHEMAS[kind])
    samples_key = {"batch_completed": "size", "epoch_completed": "samples",
                   "validation_completed": "samples"}.get(kind)
    if samples_key:
        correct, samples = result["correct"], result[samples_key]
        if correct > samples:
            raise EventError(f"data.correct ({correct}) exceeds data.{samples_key} ({samples})")
        if result["accuracy"] != correct / samples:
            raise EventError(f"data.accuracy must equal data.correct / data.{samples_key}")
    return result


# --- events ---------------------------------------------------------------


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            # The key is not echoed: it comes from the file being rejected.
            raise EventError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise EventError(f"{name} is not allowed; every number must be finite")


_ENVELOPE: Final = ("schema", "run_id", "session", "seq", "time", "elapsed_s", "type", "data")


@dataclasses.dataclass(frozen=True, init=False)
class Event:
    """One validated, immutable event.

    The payload is stored as canonical JSON; `data` returns a new copy of it.
    """

    schema: int
    run_id: str
    session: int
    seq: int
    time: str
    elapsed_s: float
    type: EventType
    data_json: str

    def __init__(
        self,
        *,
        run_id: str,
        session: int,
        seq: int,
        time: str,
        elapsed_s: float,
        type: EventType | str,
        data: Mapping[str, Any],
        schema: int = EVENT_SCHEMA_VERSION,
    ) -> None:
        schema = _integer(1)(schema, "schema")
        if schema != EVENT_SCHEMA_VERSION:
            raise EventError(
                f"event schema {schema} is not supported; this version reads {EVENT_SCHEMA_VERSION}"
            )
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise EventError("run_id must be 1-128 characters from A-Z, a-z, 0-9, '.', '_', '-'")
        parse_timestamp(time)
        try:
            kind = EventType(type)
        except ValueError:
            raise EventError(f"unknown event type {type!r}") from None
        values = {
            "schema": schema,
            "run_id": str.__str__(run_id),
            "session": _ORDINAL(session, "session"),
            "seq": _ORDINAL(seq, "seq"),
            "time": str.__str__(time),
            "elapsed_s": _duration(elapsed_s, "elapsed_s"),
            "type": kind,
            "data_json": _canonical(_validate_payload(kind, data)),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def data(self) -> dict[str, Any]:
        return json.loads(self.data_json)

    def to_json(self) -> str:
        """The canonical single-line JSON form, without a newline."""
        record = {name: getattr(self, name) for name in _ENVELOPE if name != "data"}
        record["data"] = self.data
        return _canonical(record)

    @classmethod
    def from_json(cls, text: str) -> "Event":
        """Parse and fully validate one JSON object."""
        try:
            record = json.loads(
                text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
            )
        except EventError:
            raise
        except (ValueError, RecursionError) as error:
            raise EventError(f"not valid JSON: {type(error).__name__}: {error}") from None
        if not isinstance(record, dict) or set(record) != set(_ENVELOPE):
            raise EventError(f"an event must be an object with exactly the keys {list(_ENVELOPE)}")
        return cls(**record)


def check_order(previous: Event | None, event: Event) -> None:
    """Raise unless `event` may directly follow `previous` in one run's event stream.

    With no `previous`, `event` must open a session.
    """
    if previous is not None:
        if event.run_id != previous.run_id:
            raise EventError(f"run_id changed from {previous.run_id!r} to {event.run_id!r}")
        if event.seq <= previous.seq:
            raise EventError(f"seq must increase: {event.seq} after {previous.seq}")
        if event.session < previous.session:
            raise EventError(f"session went back from {previous.session} to {event.session}")
    opens = previous is None or event.session != previous.session
    opener = EventType.RUN_STARTED if event.session == 1 else EventType.RUN_RESUMED
    if opens:
        if event.type != opener:
            raise EventError(f"session {event.session} must open with {opener}, got {event.type}")
    elif event.type in (EventType.RUN_STARTED, EventType.RUN_RESUMED):
        raise EventError(f"{event.type} may only open a session")
    elif previous.type in TERMINAL_TYPES:
        raise EventError(f"session {event.session} was already closed by {previous.type}")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EventSequencer:
    """Creates the events of one session, numbering and timing them. Not thread-safe.

    For a new run give only `run_id`. To resume, also give the last event of the
    existing log as `previous`: the session and `seq` continue from it.
    A rejected event consumes no sequence number.
    """

    def __init__(
        self,
        run_id: str,
        *,
        previous: Event | None = None,
        clock: Callable[[], datetime] = _utc_now,
        monotonic: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise EventError("run_id must be 1-128 characters from A-Z, a-z, 0-9, '.', '_', '-'")
        if previous is not None and previous.run_id != run_id:
            raise EventError(f"previous event belongs to run {previous.run_id!r}, not {run_id!r}")
        self.run_id = run_id
        self.session = 1 if previous is None else previous.session + 1
        self._last = previous
        self._clock = clock
        self._monotonic = monotonic
        self._start = monotonic()

    def create(self, type: EventType | str, data: Mapping[str, Any]) -> Event:
        event = Event(
            run_id=self.run_id,
            session=self.session,
            seq=1 if self._last is None else self._last.seq + 1,
            time=format_timestamp(self._clock()),
            elapsed_s=self._monotonic() - self._start,
            type=type,
            data=data,
        )
        check_order(self._last, event)
        self._last = event
        return event


# --- sinks and the JSONL log ----------------------------------------------


class EventSink(Protocol):
    def write(self, event: Event) -> None: ...
    def close(self) -> None: ...


class MemorySink:
    """Keeps events in a list, for tests."""

    def __init__(self) -> None:
        self._events: list[Event] = []

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def write(self, event: Event) -> None:
        self._events.append(event)

    def close(self) -> None:
        pass


class ConsoleSink:
    """Writes the same JSON lines to a text stream (stdout by default), which it never closes."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream

    def write(self, event: Event) -> None:
        stream = sys.stdout if self._stream is None else self._stream
        try:
            stream.write(event.to_json() + "\n")
            stream.flush()
        except (OSError, ValueError) as error:  # ValueError: the stream is closed
            raise EventIOError(f"could not write an event to the console: {error}") from error

    def close(self) -> None:
        pass


def read_events(path: str | PathLike[str]) -> tuple[Event, ...]:
    """Every event of a JSONL log, in file order. Any bad line fails the whole read."""
    try:
        with open(path, "rb") as file:
            content = file.read()
    except OSError as error:
        raise EventIOError(f"could not read the event log: {error}") from error
    if not content:
        return ()
    *lines, tail = content.split(b"\n")
    if tail:
        raise EventError(f"line {len(lines) + 1}: truncated record, no terminating newline")
    events: list[Event] = []
    for number, line in enumerate(lines, start=1):
        try:
            event = Event.from_json(line.decode("utf-8"))
            check_order(events[-1] if events else None, event)
        except UnicodeDecodeError:
            raise EventError(f"line {number}: not valid UTF-8") from None
        except EventError as error:
            raise EventError(f"line {number}: {error}") from None
        events.append(event)
    return tuple(events)


class JsonlFileSink:
    """Appends events to a JSONL log. The parent directory must already exist.

    An existing file is validated first and left untouched if it is not a valid
    log. After a failed or interrupted write the sink refuses further writes,
    because the file may end in a partial record.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        try:
            # Raw binary append: nothing is buffered in this process and nothing is truncated.
            self._file = open(path, "ab", buffering=0)
        except OSError as error:
            raise EventIOError(f"could not open the event log: {error}") from error
        try:
            existing = read_events(path)
        except TrainingError:
            self._file.close()
            raise
        self._last = existing[-1] if existing else None
        self._incomplete = False

    @property
    def last_event(self) -> Event | None:
        """The last event in the log; pass it to `EventSequencer` to resume."""
        return self._last

    def write(self, event: Event) -> None:
        if self._file.closed:
            raise EventIOError("the event log is closed")
        if self._incomplete:
            raise EventIOError("an earlier write failed; the event log may end in a partial record")
        if not isinstance(event, Event):
            raise EventError(f"expected an Event, got {type(event).__name__}")
        check_order(self._last, event)
        remaining = memoryview((event.to_json() + "\n").encode("utf-8"))
        # Cleared only on success, so an exception of any kind, including
        # KeyboardInterrupt, leaves the sink closed to further writes.
        self._incomplete = True
        try:
            while remaining:
                written = self._file.write(remaining)
                if not written:
                    raise OSError("no bytes could be written")
                remaining = remaining[written:]
        except OSError as error:
            raise EventIOError(f"could not write to the event log: {error}") from error
        self._last = event
        self._incomplete = False

    def close(self) -> None:
        try:
            self._file.close()
        except OSError as error:
            raise EventIOError(f"could not close the event log: {error}") from error

    def __enter__(self) -> "JsonlFileSink":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
