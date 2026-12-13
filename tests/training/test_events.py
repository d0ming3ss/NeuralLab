"""Event schema, immutability, timestamps and sequencing."""

import copy
import dataclasses
import json
import pickle
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from nnlab.training.environment import describe_environment
from nnlab.training.errors import TrainingError
from nnlab.training.events import (
    EVENT_SCHEMA_VERSION,
    PAYLOAD_SCHEMAS,
    TERMINAL_TYPES,
    Event,
    EventError,
    EventSequencer,
    EventType,
    MemorySink,
    check_order,
    format_timestamp,
    parse_timestamp,
    redact_paths,
)
from nnlab.training.metrics import BatchMetrics, EpochMetrics, EvalMetrics, aggregate
from nnlab.training.seeding import RandomStreams

SRC = Path(__file__).resolve().parents[2] / "src"
RUN_ID = "20261211T101500Z-blobs-3f9a2c"
TIME = "2026-12-11T10:15:03.412Z"

PAYLOADS = {
    "run_started": {
        "config": {"seed": 7, "model": {"layer_sizes": [2, 8, 2]}},
        "seeds": {"seed": 7, "data_seed": 7},
        "environment": {"numpy": "2.4.6"},
        "dataset": {"fingerprint": "sha256:" + "0" * 64,
                    "sizes": {"train": 70, "val": 15, "test": 15}},
        "backend": {"name": "numpy"},
    },
    "run_resumed": {"from_epoch": 3, "checkpoint": "checkpoints/latest.npz"},
    "epoch_started": {"epoch": 1, "num_batches": 5},
    "batch_completed": {
        "epoch": 1, "batch": 1, "step": 1, "size": 4, "loss": 0.5, "correct": 3,
        "accuracy": 0.75, "learning_rate": 0.001, "samples_seen": 4,
    },
    "validation_completed": {
        "split": "val", "epoch": 0, "loss": 0.7, "correct": 1, "samples": 4, "duration_s": 0.1,
        "accuracy": 0.25, "improved": False, "best_epoch": None, "best_value": None,
        "bad_rounds": 0,
    },
    "epoch_completed": {
        "epoch": 1, "loss": 0.5, "correct": 3, "samples": 4, "batches": 1, "duration_s": 2.0,
        "learning_rate": 0.001, "accuracy": 0.75, "samples_per_s": 2.0,
    },
    "checkpoint_saved": {
        "kind": "latest", "epoch": 1, "path": "checkpoints/latest.npz", "bytes": 100,
        "duration_s": 0.01,
    },
    "early_stopping_triggered": {"epoch": 5, "best_epoch": 2, "best_value": 0.4, "patience": 3},
    "training_completed": {
        "status": "completed", "epochs_completed": 5, "best_epoch": 2, "best_value": 0.4,
        "total_duration_s": 9.5,
    },
    "training_interrupted": {
        "epoch": 2, "step": 8, "last_checkpoint_epoch": 1, "abort": False,
    },
    "training_failed": {
        "error_type": "NonFiniteError", "message": "gradient is not finite", "phase": "train",
        "quantity": "gradient", "names": ["W1", "b1"], "epoch": 2, "step": 8,
        "last_checkpoint_epoch": None,
    },
}


def payload(kind, /, **changes):
    return {**copy.deepcopy(PAYLOADS[kind]), **changes}


def event(kind="epoch_started", data=None, **changes):
    arguments = {
        "run_id": RUN_ID, "session": 1, "seq": 1, "time": TIME, "elapsed_s": 0.0,
        "type": kind, "data": payload(kind) if data is None else data,
    }
    return Event(**{**arguments, **changes})


def sequencer(previous=None):
    """A sequencer with a fixed clock and a monotonic clock that advances 1 s per reading."""
    ticks = iter(range(100, 10_000))
    return EventSequencer(
        RUN_ID,
        previous=previous,
        clock=lambda: datetime(2026, 12, 11, 10, 15, tzinfo=timezone.utc),
        monotonic=lambda: float(next(ticks)),
    )


# --- types and payloads ---------------------------------------------------


def test_the_supported_event_types_and_their_names():
    names = {
        "run_started", "run_resumed", "epoch_started", "batch_completed",
        "validation_completed", "epoch_completed", "checkpoint_saved",
        "early_stopping_triggered", "training_completed", "training_interrupted",
        "training_failed",
    }
    assert {t.value for t in EventType} == names == set(PAYLOADS) == set(PAYLOAD_SCHEMAS)
    assert TERMINAL_TYPES == {"training_completed", "training_interrupted", "training_failed"}


@pytest.mark.parametrize("kind", list(PAYLOADS))
def test_every_type_round_trips(kind):
    original = event(kind)
    assert original.type is EventType(kind)
    assert original.data == PAYLOADS[kind]
    assert Event.from_json(original.to_json()) == original


@pytest.mark.parametrize("kind", list(PAYLOADS))
def test_every_key_is_required_and_no_other_is_allowed(kind):
    for key in PAYLOADS[kind]:
        data = payload(kind)
        del data[key]
        with pytest.raises(EventError, match="missing key"):
            event(kind, data)
    with pytest.raises(EventError, match="unknown key"):
        event(kind, payload(kind, extra=1))


@pytest.mark.parametrize("kind", ["training_paused", "", "RUN_STARTED", None, 3, []])
def test_unknown_types_are_rejected(kind):
    with pytest.raises(EventError, match="unknown event type"):
        event(kind, {})


@pytest.mark.parametrize(
    "kind, change",
    [
        ("epoch_started", {"epoch": 0}),
        ("epoch_started", {"epoch": True}),
        ("epoch_started", {"epoch": 1.0}),
        ("epoch_started", {"epoch": "1"}),
        ("epoch_started", {"num_batches": 2**63}),
        ("batch_completed", {"correct": 5}),
        ("batch_completed", {"accuracy": 0.5}),
        ("batch_completed", {"loss": True}),
        ("batch_completed", {"loss": None}),
        ("batch_completed", {"learning_rate": 0.0}),
        ("validation_completed", {"split": "test"}),
        ("validation_completed", {"improved": 1}),
        ("validation_completed", {"best_epoch": 0}),
        ("epoch_completed", {"duration_s": -1.0}),
        ("checkpoint_saved", {"kind": "final"}),
        ("checkpoint_saved", {"path": "/abs/latest.npz"}),
        ("checkpoint_saved", {"path": "../latest.npz"}),
        ("checkpoint_saved", {"path": "checkpoints\\latest.npz"}),
        ("checkpoint_saved", {"path": ""}),
        ("training_completed", {"status": "failed"}),
        ("training_interrupted", {"abort": "no"}),
        ("training_failed", {"phase": "setup"}),
        ("training_failed", {"names": "W1"}),
        ("training_failed", {"names": [1]}),
        ("training_failed", {"error_type": ""}),
        ("run_started", {"config": [1]}),
        ("run_started", {"dataset": {"fingerprint": "abc",
                                     "sizes": {"train": 1, "val": 1, "test": 1}}}),
        ("run_started", {"dataset": {"fingerprint": "sha256:" + "0" * 64,
                                     "sizes": {"train": 1, "val": 1}}}),
    ],
)
def test_invalid_payload_values_are_rejected(kind, change):
    with pytest.raises(EventError):
        event(kind, payload(kind, **change))


@pytest.mark.parametrize("data", [0, 1.5, [], "{}"])
def test_payload_must_be_an_object(data):
    with pytest.raises(EventError, match="must be an object"):
        event("epoch_started", data)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), np.float32("nan")])
def test_non_finite_numbers_are_rejected_at_any_depth(value):
    with pytest.raises(EventError, match="finite"):
        event("run_started", payload("run_started", config={"a": [1, {"b": (value,)}]}))
    with pytest.raises(EventError, match="finite"):
        event("batch_completed", payload("batch_completed", loss=value))


@pytest.mark.parametrize(
    "value",
    [object(), {1, 2}, b"bytes", 1j, np.zeros(2), np.bool_(True), datetime(2026, 1, 1), Path("a"),
     RandomStreams(seed=1, data_seed=1)],
    ids=lambda v: type(v).__name__,
)
def test_arbitrary_objects_are_rejected_not_stringified(value):
    with pytest.raises(EventError, match="not a JSON value"):
        event("run_started", payload("run_started", backend={"x": [value]}))


def test_non_string_keys_cycles_and_surrogates_are_rejected():
    cyclic = []
    cyclic.append(cyclic)
    for value, message in [({1: 2}, "non-string key"), (cyclic, "nested"),
                           ("\udcff", "not valid Unicode"), (2**63, "must be in")]:
        with pytest.raises(EventError, match=message):
            event("run_started", payload("run_started", backend={"x": value}))


def test_numpy_scalars_become_plain_numbers():
    result = event("batch_completed", payload(
        "batch_completed", size=np.int64(4), correct=np.int64(3), loss=np.float32(0.5)
    ))
    assert result == event("batch_completed")


# --- paths ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "/Users/someone/runs",
        "/home/someone/runs",
        "/opt/data",
        "~/runs",
        "~someone/runs",
        "C:\\Users\\someone",
        "file:///etc/hosts",
        "could not open '/Users/some one/runs/latest.npz'",
        "temporary file /var/folders/ab/xyz/T/x",
        "path=/private/tmp/x",
        """could not open "/Volumes/someone's disk/x" """,
    ],
)
def test_user_specific_paths_are_rejected_and_can_be_redacted(text):
    for data in (
        payload("training_failed", message=text),
        payload("training_failed", names=[text]),
    ):
        with pytest.raises(EventError, match="path") as caught:
            event("training_failed", data)
        assert "someone" not in str(caught.value) and "some one" not in str(caught.value)
        assert "disk" not in str(caught.value)
    with pytest.raises(EventError, match="path"):
        event("run_started", payload("run_started", config={text: 1}))
    cleaned = redact_paths(text)
    assert "<path>" in cleaned and "some" not in cleaned and "disk" not in cleaned
    event("training_failed", payload("training_failed", message=cleaned))


@pytest.mark.parametrize(
    "text",
    ["experiments/runs", "checkpoints/tmp/x", "loss / accuracy", "about ~5/10", "a/home/b",
     "ratio 3/4", "https://example.org/page"],
)
def test_ordinary_text_is_not_mistaken_for_a_path(text):
    assert redact_paths(text) == text
    assert event("training_failed", payload("training_failed", message=text))


def test_redaction_keeps_the_surrounding_message():
    message = "[Errno 28] No space left on device: '/Users/someone/run/latest.npz'"
    assert redact_paths(message) == "[Errno 28] No space left on device: '<path>'"


# --- envelope -------------------------------------------------------------


@pytest.mark.parametrize("schema", [0, 2, 1.0, "1", True, None])
def test_schema_version_must_be_supported(schema):
    with pytest.raises(EventError, match="schema"):
        event(schema=schema)


def test_schema_version_is_written_explicitly():
    assert json.loads(event().to_json())["schema"] == EVENT_SCHEMA_VERSION == 1


@pytest.mark.parametrize("run_id", ["", "a/b", "..", "a b", "x" * 129, 5, None, "run\n"])
def test_invalid_run_ids_are_rejected(run_id):
    with pytest.raises(EventError, match="run_id"):
        event(run_id=run_id)
    with pytest.raises(EventError, match="run_id"):
        EventSequencer(run_id)


@pytest.mark.parametrize("field", ["session", "seq"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "1", None])
def test_session_and_seq_start_at_one(field, value):
    with pytest.raises(EventError, match=field):
        event(**{field: value})


@pytest.mark.parametrize("value", [-0.001, float("nan"), float("inf"), True, "0", None])
def test_elapsed_time_must_be_finite_and_non_negative(value):
    with pytest.raises(EventError, match="elapsed_s"):
        event(elapsed_s=value)


def test_timestamps_are_converted_to_utc_with_milliseconds():
    local = datetime(2026, 12, 11, 11, 15, 3, 412_999, tzinfo=timezone(timedelta(hours=1)))
    assert format_timestamp(local) == TIME
    parsed = parse_timestamp(TIME)
    assert parsed == datetime(2026, 12, 11, 10, 15, 3, 412_000, tzinfo=timezone.utc)
    assert parsed.utcoffset() == timedelta(0)


@pytest.mark.parametrize("moment", [datetime(2026, 1, 1), "2026-01-01", None])
def test_naive_or_non_datetime_clocks_are_rejected(moment):
    with pytest.raises(EventError, match="timezone-aware"):
        format_timestamp(moment)


@pytest.mark.parametrize(
    "text",
    [
        "2026-12-11T10:15:03Z",
        "2026-12-11T10:15:03.412",
        "2026-12-11T10:15:03.412+00:00",
        "2026-12-11 10:15:03.412Z",
        "2026-13-11T10:15:03.412Z",
        "2026-02-30T10:15:03.412Z",
        "2026-12-11T24:15:03.412Z",
        TIME + "\n",
        "",
        None,
        1_765_448_103,
    ],
)
def test_malformed_timestamps_are_rejected(text):
    with pytest.raises(EventError):
        event(time=text)


# --- immutability and serialization ---------------------------------------


def test_events_are_immutable():
    source = payload("training_failed")
    original = event("training_failed", source)
    line = original.to_json()
    source["names"].append("W9")
    original.data["names"].append("W9")
    assert original.to_json() == line
    with pytest.raises(dataclasses.FrozenInstanceError):
        original.seq = 2
    assert hash(original) == hash(Event.from_json(line))
    assert pickle.loads(pickle.dumps(original)) == original == copy.deepcopy(original)


def test_serialization_is_canonical_and_independent_of_key_order():
    data = payload("batch_completed")
    reordered = dict(reversed(list(data.items())))
    line = event("batch_completed", data).to_json()
    assert event("batch_completed", reordered).to_json() == line
    assert line == json.dumps(
        json.loads(line), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert "\n" not in line and line.isascii()
    unicode_line = event("training_failed", payload("training_failed", message="błąd\u2028x"))
    assert unicode_line.to_json().isascii()
    assert unicode_line.data["message"] == "błąd\u2028x"


def test_from_json_rejects_duplicate_keys_at_any_depth():
    line = event().to_json()
    for bad in (
        line.replace('"seq":1', '"seq":1,"seq":2'),
        line.replace('"epoch":1', '"epoch":1,"epoch":1'),
    ):
        assert bad != line
        with pytest.raises(EventError, match="duplicate"):
            Event.from_json(bad)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"])
def test_from_json_rejects_non_finite_numbers(literal):
    line = event("batch_completed").to_json().replace('"loss":0.5', f'"loss":{literal}')
    assert literal in line
    with pytest.raises(EventError, match="finite"):
        Event.from_json(line)


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "1", "null", '{"schema":1}', "[" * 100_000, '{"a":' + "9" * 5000 + "}"],
    ids=["empty", "open", "list", "number", "null", "keys", "deep", "huge-int"],
)
def test_from_json_rejects_malformed_text(text):
    with pytest.raises(EventError):
        Event.from_json(text)


def test_from_json_rejects_extra_and_missing_envelope_keys():
    record = json.loads(event().to_json())
    for bad in ({**record, "extra": 1}, {k: v for k, v in record.items() if k != "schema"}):
        with pytest.raises(EventError, match="exactly the keys"):
            Event.from_json(json.dumps(bad))


def test_event_errors_belong_to_the_training_family():
    assert issubclass(EventError, TrainingError) and issubclass(EventError, ValueError)


# --- the records of other modules fit the payload schemas ------------------


def test_metric_records_are_valid_payloads():
    totals = aggregate([BatchMetrics(loss=0.3, correct=2, size=3)])
    epoch = EpochMetrics.from_aggregate(totals, epoch=1, duration_s=0.0, learning_rate=0.1)
    assert event("epoch_completed", dataclasses.asdict(epoch)).data["samples_per_s"] is None
    val = EvalMetrics.from_aggregate(totals, split="val", epoch=1, duration_s=0.2)
    selection = {"improved": True, "best_epoch": 1, "best_value": val.loss, "bad_rounds": 0}
    event("validation_completed", {**dataclasses.asdict(val), **selection})


def test_seed_and_environment_descriptions_are_valid_payloads():
    seeds = RandomStreams(seed=2**63 - 1, data_seed=0).describe()
    data = payload("run_started", seeds=seeds, environment=describe_environment())
    assert event("run_started", data).data["seeds"] == seeds


# --- sequencing -----------------------------------------------------------


def test_sequencer_numbers_and_times_events():
    source = sequencer()
    first = source.create("run_started", payload("run_started"))
    second = source.create(EventType.EPOCH_STARTED, payload("epoch_started"))
    assert (first.seq, second.seq, first.session, second.session) == (1, 2, 1, 1)
    assert (first.elapsed_s, second.elapsed_s) == (1.0, 2.0)
    assert first.time == second.time == "2026-12-11T10:15:00.000Z"
    assert first.run_id == RUN_ID


def test_creating_events_does_not_change_earlier_ones():
    source = sequencer()
    first = source.create("run_started", payload("run_started"))
    line = first.to_json()
    source.create("epoch_started", payload("epoch_started"))
    assert first.to_json() == line


def test_sequence_numbers_do_not_depend_on_the_wall_clock():
    moments = iter([datetime(2030, 1, 1, tzinfo=timezone.utc),
                    datetime(2000, 1, 1, tzinfo=timezone.utc)])
    source = EventSequencer(RUN_ID, clock=lambda: next(moments))
    first = source.create("run_started", payload("run_started"))
    second = source.create("epoch_started", payload("epoch_started"))
    assert (first.seq, second.seq) == (1, 2)


def test_a_rejected_event_consumes_no_sequence_number():
    source = sequencer()
    source.create("run_started", payload("run_started"))
    with pytest.raises(EventError):
        source.create("epoch_started", {"epoch": 0, "num_batches": 1})
    assert source.create("epoch_started", payload("epoch_started")).seq == 2


def test_a_monotonic_clock_running_backwards_is_rejected():
    ticks = iter([5.0, 4.0])
    source = EventSequencer(RUN_ID, monotonic=lambda: next(ticks))
    with pytest.raises(EventError, match="elapsed_s"):
        source.create("run_started", payload("run_started"))


def test_a_resumed_session_continues_the_run():
    first = sequencer()
    first.create("run_started", payload("run_started"))
    last = first.create("training_interrupted", payload("training_interrupted"))
    resumed = sequencer(previous=last)
    opened = resumed.create("run_resumed", payload("run_resumed"))
    assert (resumed.session, opened.session, opened.seq) == (2, 2, last.seq + 1)
    assert opened.run_id == last.run_id


def test_a_crashed_session_without_a_terminal_event_can_be_resumed():
    first = sequencer()
    last = first.create("run_started", payload("run_started"))
    assert sequencer(previous=last).create("run_resumed", payload("run_resumed")).session == 2


def test_session_boundaries_are_enforced():
    source = sequencer()
    with pytest.raises(EventError, match="open with run_started"):
        source.create("epoch_started", payload("epoch_started"))
    with pytest.raises(EventError, match="open with run_started"):
        source.create("run_resumed", payload("run_resumed"))
    started = source.create("run_started", payload("run_started"))
    for kind in ("run_started", "run_resumed"):
        with pytest.raises(EventError, match="only open a session"):
            source.create(kind, payload(kind))
    with pytest.raises(EventError, match="open with run_resumed"):
        sequencer(previous=started).create("epoch_started", payload("epoch_started"))


@pytest.mark.parametrize("terminal", sorted(TERMINAL_TYPES))
def test_nothing_follows_a_terminal_event_in_a_session(terminal):
    source = sequencer()
    source.create("run_started", payload("run_started"))
    source.create(terminal, payload(terminal))
    for kind in ("epoch_started", terminal):
        with pytest.raises(EventError, match="already closed"):
            source.create(kind, payload(kind))


def test_previous_event_must_belong_to_the_same_run():
    with pytest.raises(EventError, match="belongs to run"):
        EventSequencer("other-run", previous=event("run_started"))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"seq": 5}, "seq must increase"),
        ({"seq": 4}, "seq must increase"),
        ({"run_id": "other"}, "run_id changed"),
        ({"session": 1}, "session went back"),
    ],
)
def test_check_order(change, message):
    previous = event("run_resumed", session=2, seq=5)
    arguments = {"session": 2, "seq": 6, **change}
    with pytest.raises(EventError, match=message):
        check_order(previous, event("epoch_started", **arguments))


def test_memory_sink_keeps_order():
    sink = MemorySink()
    source = sequencer()
    events = [source.create(k, payload(k)) for k in ("run_started", "epoch_started")]
    for item in events:
        sink.write(item)
    sink.close()
    assert sink.events == tuple(events)


# --- imports --------------------------------------------------------------


def test_events_and_metrics_import_neither_numpy_nor_a_backend():
    code = (
        "import sys, nnlab.training.events, nnlab.training.metrics\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('nnlab', 'numpy', 'torch')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == str(
        ["nnlab", "nnlab.training", "nnlab.training.errors", "nnlab.training.events",
         "nnlab.training.metrics"]
    )
