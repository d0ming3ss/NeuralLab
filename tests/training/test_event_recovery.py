"""Event logs that end in an unfinished record: identification, explicit recovery, continuity.

The strict reader (`events.read_events`) and `JsonlFileSink` are unchanged: they still refuse
such a log. Only `runs.recover_event_log`, called explicitly, repairs it.
"""

import errno
import hashlib

import pytest
from trainer_fakes import ScriptedBackend, make_config, run

import nnlab.training.checkpoint as ckpt
from nnlab.training.events import (
    EventError,
    EventSequencer,
    EventType,
    JsonlFileSink,
    check_order,
    read_events,
)
from nnlab.training.runs import (
    RunError,
    _json_prefix,
    inspect_event_log,
    recover_event_log,
)


@pytest.fixture(scope="module")
def log_bytes():
    """The JSONL bytes of a short, complete run (one session)."""
    _, events = run(make_config(epochs=2), ScriptedBackend())
    return b"".join((e.to_json() + "\n").encode() for e in events)


@pytest.fixture
def log(tmp_path, log_bytes):
    path = tmp_path / "events.jsonl"
    path.write_bytes(log_bytes)
    return path


def lines(data: bytes) -> list[bytes]:
    return data.split(b"\n")[:-1]


# --- the JSON prefix scanner -------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ('{"a":1}', "complete"), ('{"a":[1,2.5e-3,true,null,"x\\"y\\u00e9"]}', "complete"),
    ("", "incomplete"), ("{", "incomplete"), ('{"a', "incomplete"), ('{"a":', "incomplete"),
    ('{"a":-', "incomplete"), ('{"a":1.', "incomplete"), ('{"a":1e', "incomplete"),
    ('{"a":1e+', "incomplete"), ('{"a":tr', "incomplete"), ('{"a":"x\\', "incomplete"),
    ('{"a":"\\u00', "incomplete"), ('{"a":[1,', "incomplete"), ('{"a":{}', "incomplete"),
    ('{"a":1}}', "invalid"), ('{"a" :1}', "invalid"), ('{"a":01', "invalid"),
    ('{"a":01}', "invalid"), ('{"a":1.e5}', "invalid"), ('{"a":tru}', "invalid"),
    ('{"a":"\\x"}', "invalid"), ('{"a":"\\u00zz"}', "invalid"), ('{a:1}', "invalid"),
    ('{"a":"\t"}', "invalid"), ('{"a":1,}', "invalid"), ('[1]x', "invalid"),
])
def test_json_prefix_classification(text, expected):
    assert _json_prefix(text) == expected


# --- inspecting ----------------------------------------------------------------------


def test_complete_log_ending_with_newline_has_nothing_to_recover(log, log_bytes):
    state = inspect_event_log(log)
    assert state.trailing == "none" and state.committed_bytes == len(log_bytes)
    assert state.events == read_events(log)
    assert recover_event_log(log) is None
    assert log.read_bytes() == log_bytes


def test_every_cut_through_the_last_record_is_identified(tmp_path, log_bytes):
    """A crash can stop the final write after any byte; each such tail is recognised."""
    committed = log_bytes[: log_bytes.rstrip(b"\n").rfind(b"\n") + 1]
    last = lines(log_bytes)[-1]
    path = tmp_path / "events.jsonl"
    for cut in range(1, len(last) + 1):
        path.write_bytes(committed + last[:cut])
        state = inspect_event_log(path)
        assert state.trailing == "uncommitted", cut
        assert state.trailing_bytes == cut
        assert state.trailing_complete == (cut == len(last))
        assert len(state.events) == len(lines(log_bytes)) - 1


def test_every_cut_through_a_batch_record_is_identified(tmp_path, log_bytes):
    """Also records with nested payloads and floats (batch_completed)."""
    records = lines(log_bytes)
    index = next(i for i, r in enumerate(records) if b'"batch_completed"' in r)
    committed = b"".join(r + b"\n" for r in records[:index])
    for cut in range(1, len(records[index])):
        (tmp_path / "e.jsonl").write_bytes(committed + records[index][:cut])
        assert inspect_event_log(tmp_path / "e.jsonl").trailing == "uncommitted"


@pytest.mark.parametrize("tail, match", [
    (b"garbage", "malformed"),
    (b'{"data":{"x":1}}}', "malformed"),
    (b'{"type":"run_started"}', "malformed"),  # not how a canonical record starts
    ('{"data":{"é'.encode(), "not ASCII"),
    (b'{"data":{"a":1, "b":2', "malformed"),  # whitespace: not canonical
])
def test_unidentifiable_tails_remain_hard_errors(log, log_bytes, tail, match):
    log.write_bytes(log_bytes + tail)
    with pytest.raises(EventError, match=match):
        inspect_event_log(log)
    with pytest.raises(EventError):
        recover_event_log(log)
    assert log.read_bytes() == log_bytes + tail


def test_malformed_middle_record_is_a_hard_error(log, log_bytes):
    records = lines(log_bytes)
    records[3] = records[3][:-5]  # a truncated record in the middle, followed by more lines
    log.write_bytes(b"".join(r + b"\n" for r in records))
    with pytest.raises(EventError, match="line 4"):
        inspect_event_log(log)
    with pytest.raises(EventError, match="line 4"):
        recover_event_log(log)


def test_empty_trailing_line_is_a_hard_error(log, log_bytes):
    log.write_bytes(log_bytes + b"\n")
    with pytest.raises(EventError, match=f"line {len(lines(log_bytes)) + 1}"):
        inspect_event_log(log)


def test_malformed_but_terminated_final_line_is_a_hard_error(log, log_bytes):
    log.write_bytes(log_bytes + b'{"data":{\n')
    with pytest.raises(EventError):
        inspect_event_log(log)


def test_a_tail_without_any_committed_event_is_not_recovered(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"data":{"conf')
    with pytest.raises(EventError, match="no committed event"):
        recover_event_log(path)


def test_strict_reader_and_sink_still_refuse_the_damaged_log(log, log_bytes):
    log.write_bytes(log_bytes + b'{"data":{"epo')
    with pytest.raises(EventError, match="truncated"):
        read_events(log)
    with pytest.raises(EventError):
        JsonlFileSink(log)


# --- recovering --------------------------------------------------------------------------


def damage(log, log_bytes):
    """Replace the final terminal record by an unfinished copy of it."""
    committed = log_bytes[: log_bytes.rstrip(b"\n").rfind(b"\n") + 1]
    damaged = committed + lines(log_bytes)[-1][:40]
    log.write_bytes(damaged)
    return committed, damaged


def test_recovery_preserves_the_original_and_keeps_the_committed_prefix(log, log_bytes):
    committed, damaged = damage(log, log_bytes)
    report = recover_event_log(log)
    digest = hashlib.sha256(damaged).hexdigest()
    assert report.preserved_as == f"events.jsonl.damaged-{digest[:16]}"
    assert report.original_sha256 == digest
    assert (report.discarded_bytes, report.discarded_record_complete) == (40, False)
    assert report.committed_events == len(lines(log_bytes)) - 1
    assert (log.parent / report.preserved_as).read_bytes() == damaged  # original kept
    assert log.read_bytes() == committed  # every committed byte unchanged
    assert [e.to_json().encode() for e in read_events(log)] == lines(log_bytes)[:-1]
    assert recover_event_log(log) is None  # nothing left to do


def test_recovery_is_deterministic(tmp_path, log_bytes):
    names = []
    for name in ("a", "b"):
        directory = tmp_path / name
        directory.mkdir()
        damage(directory / "events.jsonl", log_bytes)
        names.append(recover_event_log(directory / "events.jsonl").preserved_as)
        assert (directory / "events.jsonl").read_bytes() == (tmp_path / "a/events.jsonl").read_bytes()
    assert names[0] == names[1]


def test_existing_preserved_copy_with_other_content_blocks_recovery(log, log_bytes):
    _, damaged = damage(log, log_bytes)
    name = f"events.jsonl.damaged-{hashlib.sha256(damaged).hexdigest()[:16]}"
    (log.parent / name).write_bytes(b"something else")
    with pytest.raises(RunError, match="different content"):
        recover_event_log(log)
    assert log.read_bytes() == damaged


def test_failed_recovery_leaves_the_damaged_log_untouched(log, log_bytes, monkeypatch):
    _, damaged = damage(log, log_bytes)
    real = ckpt._replace

    def replace(source, destination):
        if destination.name == "events.jsonl":
            raise OSError(errno.EIO, "I/O error")
        real(source, destination)

    monkeypatch.setattr(ckpt, "_replace", replace)
    with pytest.raises(RunError, match="recovery failed"):
        recover_event_log(log)
    assert log.read_bytes() == damaged
    assert sorted(p.name for p in log.parent.iterdir())[0] == "events.jsonl"


def test_recovered_log_continues_with_the_next_session_and_seq(log, log_bytes):
    committed, _ = damage(log, log_bytes)
    recover_event_log(log)
    last = read_events(log)[-1]
    assert last.type != EventType.TRAINING_COMPLETED  # the unfinished terminal record is gone
    sequencer = EventSequencer(last.run_id, previous=last)
    with JsonlFileSink(log) as sink:
        sink.write(sequencer.create(EventType.RUN_RESUMED,
                                    {"from_epoch": 1, "checkpoint": "checkpoints/latest.npz"}))
    events = read_events(log)
    assert log.read_bytes().startswith(committed)
    assert events[-1].session == last.session + 1 and events[-1].seq == last.seq + 1
    previous = None
    for event in events:
        check_order(previous, event)
        previous = event
    # The crashed session has no terminal event: nothing was fabricated.
    assert not any(e.type == EventType.TRAINING_COMPLETED for e in events)
