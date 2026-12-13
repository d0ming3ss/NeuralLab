"""The JSONL event log and the console sink. Files are written only under `tmp_path`."""

import io
import json

import pytest

from nnlab.training.errors import TrainingError
from nnlab.training.events import (
    ConsoleSink,
    EventError,
    EventIOError,
    EventSequencer,
    JsonlFileSink,
    read_events,
)

RUN_ID = "run-1"


def session(previous=None, kinds=None):
    source = EventSequencer(RUN_ID, previous=previous)
    opener = (
        ("run_started", {
            "config": {}, "seeds": {}, "environment": {}, "backend": {},
            "dataset": {"fingerprint": "sha256:" + "a" * 64,
                        "sizes": {"train": 7, "val": 2, "test": 1}},
        })
        if previous is None
        else ("run_resumed", {"from_epoch": 1, "checkpoint": "checkpoints/latest.npz"})
    )
    rest = kinds if kinds is not None else [1, 2, 3]
    events = [source.create(*opener)]
    events += [source.create("epoch_started", {"epoch": e, "num_batches": 2}) for e in rest]
    return events


def write(path, events):
    with JsonlFileSink(path) as sink:
        for item in events:
            sink.write(item)


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "events.jsonl"
    events = session()
    write(path, events)
    return path, events


def test_round_trip_preserves_events_and_order(log):
    path, events = log
    assert read_events(path) == tuple(events)
    assert [e.seq for e in read_events(path)] == [1, 2, 3, 4]


def test_one_newline_terminated_utf8_object_per_line(log):
    path, events = log
    content = path.read_bytes()
    assert content == b"".join(e.to_json().encode("utf-8") + b"\n" for e in events)
    assert content.endswith(b"\n") and content.count(b"\n") == len(events)
    lines = content.decode("utf-8").split("\n")[:-1]
    assert all(isinstance(json.loads(line), dict) for line in lines)


def test_each_record_is_visible_before_the_sink_is_closed(tmp_path):
    path = tmp_path / "events.jsonl"
    events = session()
    with JsonlFileSink(path) as sink:
        for count, item in enumerate(events, start=1):
            sink.write(item)
            assert read_events(path) == tuple(events[:count])


def test_reopening_appends_a_resumed_session(log):
    path, first = log
    original = path.read_bytes()
    with JsonlFileSink(path) as sink:
        assert sink.last_event == first[-1]
        second = session(previous=sink.last_event)
        for item in second:
            sink.write(item)
    assert path.read_bytes().startswith(original)
    assert read_events(path) == tuple(first + second)
    assert [e.session for e in read_events(path)] == [1] * 4 + [2] * 4
    assert [e.seq for e in read_events(path)] == list(range(1, 9))


def test_an_empty_or_new_log_has_no_events(tmp_path):
    path = tmp_path / "events.jsonl"
    with JsonlFileSink(path) as sink:
        assert sink.last_event is None
    assert read_events(path) == ()


def test_out_of_order_and_duplicate_events_are_not_written(log):
    path, events = log
    original = path.read_bytes()
    with JsonlFileSink(path) as sink:
        for bad in (events[-1], events[1], events[0]):
            with pytest.raises(EventError):
                sink.write(bad)
        with pytest.raises(EventError, match="expected an Event"):
            sink.write(events[0].to_json())
    assert path.read_bytes() == original


def lines_of(path):
    return path.read_bytes().split(b"\n")[:-1]


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda lines: [lines[0], b"not json", *lines[1:]], "line 2: not valid JSON"),
        (lambda lines: [lines[0], b"", *lines[1:]], "line 2: not valid JSON"),
        (lambda lines: [*lines, b""], "line 5: not valid JSON"),
        (lambda lines: [lines[0], lines[1][:20], *lines[2:]], "line 2: not valid JSON"),
        (lambda lines: [lines[0] + lines[1], *lines[2:]], "line 1: not valid JSON"),
        (lambda lines: [lines[0], b"[1]", *lines[1:]], "line 2: an event must be"),
        (lambda lines: [lines[0], b"\xff", *lines[1:]], "line 2: not valid UTF-8"),
        (lambda lines: [b"\xef\xbb\xbf" + lines[0], *lines[1:]], "line 1: not valid JSON"),
        (lambda lines: [lines[0], lines[1].replace(b'"seq":2', b'"seq":2,"seq":2')],
         "line 2: duplicate"),
        (lambda lines: [lines[0], lines[1].replace(b'"epoch":1', b'"epoch":NaN')],
         "line 2: NaN is not allowed"),
        (lambda lines: [lines[0], lines[1].replace(b'"epoch":1', b'"epoch":1e999')],
         "line 2: data.epoch"),
        (lambda lines: [lines[0], lines[1].replace(b'"schema":1', b'"schema":2')],
         "line 2: event schema 2"),
        (lambda lines: [lines[0], lines[1].replace(b"epoch_started", b"epoch_begun")],
         "line 2: unknown event type"),
        (lambda lines: [lines[0], lines[2], lines[1]], "line 3: seq must increase"),
        (lambda lines: [lines[0], lines[1], lines[1]], "line 3: seq must increase"),
        (lambda lines: lines[1:], "line 1: session 1 must open"),
    ],
    ids=["garbage", "blank", "trailing-blank", "cut", "joined", "not-object", "utf8", "bom",
         "duplicate-key", "nan", "overflow", "schema", "type", "reordered", "repeated",
         "no-opener"],
)
def test_corrupt_logs_fail_and_are_never_partly_read(log, corrupt, message):
    path, _ = log
    path.write_bytes(b"".join(line + b"\n" for line in corrupt(lines_of(path))))
    with pytest.raises(EventError, match=message):
        read_events(path)


@pytest.mark.parametrize("cut", [1, 2, 40])
def test_a_truncated_last_record_is_rejected(log, cut):
    """Even if only the newline is missing and the JSON itself is complete."""
    path, _ = log
    path.write_bytes(path.read_bytes()[:-cut])
    with pytest.raises(EventError, match="line 4: truncated"):
        read_events(path)


@pytest.mark.parametrize(
    "content", [b'{"truncated', b"unrelated notes\n", b"name,value\n1,2\n"]
)
def test_a_file_that_is_not_a_valid_log_is_left_untouched(tmp_path, content):
    path = tmp_path / "other.txt"
    path.write_bytes(content)
    with pytest.raises(EventError):
        JsonlFileSink(path)
    assert path.read_bytes() == content


def test_only_the_log_itself_is_created(log):
    path, _ = log
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("where", ["missing-parent/events.jsonl", "."])
def test_open_failures_are_reported(tmp_path, where):
    with pytest.raises(EventIOError, match="could not open"):
        JsonlFileSink(tmp_path / where)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("where", ["missing.jsonl", "."])
def test_read_failures_are_reported(tmp_path, where):
    with pytest.raises(EventIOError, match="could not read") as caught:
        read_events(tmp_path / where)
    assert isinstance(caught.value, (OSError, TrainingError))
    assert isinstance(caught.value.__cause__, OSError)


def test_writing_after_close_fails(tmp_path):
    sink = JsonlFileSink(tmp_path / "events.jsonl")
    sink.close()
    sink.close()
    with pytest.raises(EventIOError, match="closed"):
        sink.write(session()[0])


class FailingFile:
    """Writes `allowed` bytes in small pieces, then raises like a full disk."""

    closed = False

    def __init__(self, file, allowed, error=OSError(28, "No space left on device")):
        self.file, self.allowed, self.error = file, allowed, error

    def write(self, data):
        if self.allowed == 0:
            raise self.error
        count = self.file.write(bytes(data[: min(7, self.allowed)]))
        self.allowed -= count
        return count

    def close(self):
        self.file.close()


def test_short_writes_are_completed(tmp_path):
    path = tmp_path / "events.jsonl"
    events = session()
    with JsonlFileSink(path) as sink:
        sink._file = FailingFile(sink._file, allowed=10**9)
        for item in events:
            sink.write(item)
    assert read_events(path) == tuple(events)


def test_a_failed_write_is_reported_and_stops_the_sink(tmp_path):
    path = tmp_path / "events.jsonl"
    events = session()
    with JsonlFileSink(path) as sink:
        sink.write(events[0])
        sink._file = FailingFile(sink._file, allowed=10)
        with pytest.raises(EventIOError, match="No space left"):
            sink.write(events[1])
        assert sink.last_event == events[0]
        with pytest.raises(EventIOError, match="earlier write failed"):
            sink.write(events[2])
    # The partial record is detected, not skipped.
    with pytest.raises(EventError, match="line 2: truncated"):
        read_events(path)


def test_an_interrupted_write_stops_the_sink(tmp_path):
    path = tmp_path / "events.jsonl"
    events = session()
    with JsonlFileSink(path) as sink:
        sink.write(events[0])
        sink._file = FailingFile(sink._file, allowed=10, error=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            sink.write(events[1])
        size = path.stat().st_size
        with pytest.raises(EventIOError, match="earlier write failed"):
            sink.write(events[2])
        assert path.stat().st_size == size


def test_console_sink_writes_the_same_lines_and_leaves_the_stream_open():
    stream = io.StringIO()
    events = session()
    sink = ConsoleSink(stream)
    for item in events:
        sink.write(item)
    sink.close()
    assert stream.getvalue() == "".join(e.to_json() + "\n" for e in events)


def test_console_sink_defaults_to_stdout(capsys):
    item = session()[0]
    ConsoleSink().write(item)
    assert capsys.readouterr().out == item.to_json() + "\n"


def test_console_failures_are_reported():
    stream = io.StringIO()
    stream.close()
    with pytest.raises(EventIOError, match="console"):
        ConsoleSink(stream).write(session()[0])
