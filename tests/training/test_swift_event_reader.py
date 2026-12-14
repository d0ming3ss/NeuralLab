"""The app's events.jsonl reader (NNLabCore `readEvents`, via `nnlab-trace events`)
agrees with `read_events`: the same logs are accepted with the same events, and every
rejected log fails at the same line. Hand-written cases cover each rule; seeded random
mutations of a log with every event type cover the rest. Files only under `tmp_path`."""

import json
import random
import subprocess
from pathlib import Path

import pytest

from nnlab.training.events import EventError, EventSequencer, read_events

ROOT = Path(__file__).resolve().parents[2]
BINARIES = [ROOT / "apple" / "NNLabCore" / ".build" / kind / "nnlab-trace" for kind in ("release", "debug")]
BINARY = max((p for p in BINARIES if p.exists()), key=lambda p: p.stat().st_mtime, default=None)
pytestmark = pytest.mark.skipif(BINARY is None, reason="NNLabCore is not built")

DATASET = {"fingerprint": "sha256:" + "ab" * 32, "sizes": {"train": 8, "val": 4, "test": 2}}


def full_log() -> list[dict]:
    """Three sessions with every event type."""
    first = EventSequencer("run-x")
    events = [
        first.create("run_started", {"config": {"run_name": "x", "training": {"epochs": 3, "batch_size": 4},
                                                "nested": {"a": [1, 2.5, None, True, "s"]}},
                                     "seeds": {"seed": 1}, "environment": {"os": "macOS"},
                                     "backend": {"layer_sizes": [2, 3, 2]}, "dataset": DATASET}),
        first.create("validation_completed", {"split": "val", "epoch": 0, "loss": 0.7, "correct": 1, "samples": 4,
                                              "duration_s": 0.0, "accuracy": 0.25, "improved": False,
                                              "best_epoch": None, "best_value": None, "bad_rounds": 0}),
        first.create("epoch_started", {"epoch": 1, "num_batches": 2}),
        first.create("batch_completed", {"epoch": 1, "batch": 1, "step": 1, "size": 4, "loss": 0.69, "correct": 3,
                                         "accuracy": 0.75, "learning_rate": 0.01, "samples_seen": 4}),
        first.create("batch_completed", {"epoch": 1, "batch": 2, "step": 2, "size": 4, "loss": 0.5, "correct": 4,
                                         "accuracy": 1.0, "learning_rate": 0.01, "samples_seen": 8}),
        first.create("epoch_completed", {"epoch": 1, "loss": 0.6, "correct": 7, "samples": 8, "batches": 2,
                                         "duration_s": 0.1, "learning_rate": 0.01, "accuracy": 0.875,
                                         "samples_per_s": 80.0}),
        first.create("validation_completed", {"split": "val", "epoch": 1, "loss": 0.4, "correct": 3, "samples": 4,
                                              "duration_s": 0.01, "accuracy": 0.75, "improved": True,
                                              "best_epoch": 1, "best_value": 0.4, "bad_rounds": 0}),
        first.create("checkpoint_saved", {"kind": "best", "epoch": 1, "path": "checkpoints/best.npz", "bytes": 100,
                                          "duration_s": 0.001}),
        first.create("early_stopping_triggered", {"epoch": 1, "best_epoch": 1, "best_value": 0.4, "patience": 1}),
        first.create("training_completed", {"status": "early_stopped", "epochs_completed": 1, "best_epoch": 1,
                                            "best_value": 0.4, "total_duration_s": 0.2}),
    ]
    second = EventSequencer("run-x", previous=events[-1])
    events += [
        second.create("run_resumed", {"from_epoch": 1, "checkpoint": "checkpoints/latest.npz"}),
        second.create("epoch_started", {"epoch": 2, "num_batches": 2}),
        second.create("training_interrupted", {"epoch": 2, "step": 3, "last_checkpoint_epoch": 1, "abort": False}),
    ]
    third = EventSequencer("run-x", previous=events[-1])
    events += [
        third.create("run_resumed", {"from_epoch": 1, "checkpoint": "checkpoints/latest.npz"}),
        third.create("training_failed", {"error_type": "NonFiniteError", "message": "loss is nan", "phase": "train",
                                         "quantity": "loss", "names": ["W1"], "epoch": 2, "step": 3,
                                         "last_checkpoint_epoch": None}),
    ]
    return [json.loads(e.to_json()) for e in events]


def dump(records) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n" for r in records)


def deep(levels: int):
    value = 1
    for _ in range(levels):
        value = {"k": value}
    return value


def with_data(index: int, **changes):
    records = full_log()
    records[index]["data"].update(changes)
    return dump(records)


def with_field(index: int, key: str, value):
    records = full_log()
    records[index][key] = value
    return dump(records)


def without(index: int, key: str, in_data: bool = True):
    records = full_log()
    (records[index]["data"] if in_data else records[index]).pop(key)
    return dump(records)


def cases() -> dict[str, bytes]:
    good = dump(full_log())
    lines = good.split(b"\n")
    out = {
        "good": good,
        "empty": b"",
        "only_newline": b"\n",
        "truncated_tail": good[:-1],
        "partial_record": good + b'{"data":{',
        "empty_line": lines[0] + b"\n\n" + b"\n".join(lines[1:]),
        "crlf": good.replace(b"\n", b"\r\n"),
        "spaces": b"\n".join(json.dumps(json.loads(line), indent=1).replace("\n", " ").encode()
                             for line in lines[:-1]) + b"\n",
        "bom": b"\xef\xbb\xbf" + good,
        "bad_utf8": good.replace(b'"x"', b'"\xff"', 1),
        "swapped": b"\n".join([lines[0], lines[2], lines[1]] + lines[3:]),
        "duplicated": b"\n".join([lines[0], lines[1], lines[1]] + lines[2:]),
        "after_terminal": b"\n".join(lines[:10] + [lines[3]]) + b"\n",
        "duplicate_key": good.replace(b'"schema":1', b'"schema":1,"schema":1', 1),
        "nan": good.replace(b'"loss":0.69', b'"loss":NaN', 1),
        "huge_float": good.replace(b'"loss":0.69', b'"loss":1e400', 1),
        "huge_int": good.replace(b'"bytes":100', b'"bytes":9223372036854775808', 1),
        "max_int": good.replace(b'"bytes":100', b'"bytes":9223372036854775807', 1),
        "lone_surrogate": good.replace(b'"loss is nan"', b'"loss \\ud800"', 1),
        "escaped_pair": good.replace(b'"loss is nan"', b'"loss \\ud83d\\ude00"', 1),
        "schema_2": with_field(0, "schema", 2),
        "schema_true": with_field(0, "schema", True),
        "schema_float": with_field(0, "schema", 1.0),
        "extra_envelope": with_field(0, "extra", 1),
        "run_id_bad": with_field(0, "run_id", "-x"),
        "run_id_long": with_field(0, "run_id", "a" * 129),
        "time_feb_29": with_field(0, "time", "2026-02-29T00:00:00.000Z"),
        "time_leap": with_field(0, "time", "2024-02-29T23:59:59.999Z"),
        "time_hour_24": with_field(0, "time", "2026-01-01T24:00:00.000Z"),
        "time_year_0": with_field(0, "time", "0000-01-01T00:00:00.000Z"),
        "time_no_ms": with_field(0, "time", "2026-01-01T00:00:00Z"),
        "elapsed_negative": with_field(3, "elapsed_s", -0.1),
        "session_zero": with_field(0, "session", 0),
        "type_unknown": with_field(3, "type", "batch_done"),
        "data_list": with_field(3, "data", []),
        "missing_key": without(3, "loss"),
        "unknown_key": with_data(3, extra=1),
        "accuracy_off": with_data(3, accuracy=0.7500001),
        "accuracy_int": with_data(4, accuracy=1),
        "correct_too_big": with_data(3, correct=5, accuracy=1.25),
        "float_for_int": with_data(3, step=1.0),
        "bool_for_int": with_data(3, step=True),
        "zero_ordinal": with_data(2, num_batches=0),
        "zero_lr": with_data(3, learning_rate=0.0),
        "negative_duration": with_data(5, duration_s=-1.0),
        "samples_per_s_null": with_data(5, samples_per_s=None),
        "bad_choice": with_data(7, kind="final"),
        "abs_checkpoint": with_data(7, path="/abs/best.npz"),
        "dotdot_checkpoint": with_data(7, path="checkpoints/../x.npz"),
        "backslash_checkpoint": with_data(7, path="checkpoints\\x.npz"),
        "empty_error_type": with_data(14, error_type=""),
        "empty_message": with_data(14, message=""),
        "names_not_list": with_data(14, names="W1"),
        "names_empty_item": with_data(14, names=[""]),
        "fingerprint_upper": with_data(0, dataset={**DATASET, "fingerprint": "sha256:" + "AB" * 32}),
        "sizes_zero": with_data(0, dataset={**DATASET, "sizes": {"train": 0, "val": 1, "test": 1}}),
        "depth_32": with_data(0, config=deep(32)),
        "depth_33": with_data(0, config=deep(33)),
        "config_list": with_data(0, config=[1]),
        "nested_int_range": with_data(0, seeds={"s": -9223372036854775808}),
    }
    paths = {
        "path_users": "/Users/someone/x", "path_start": "/abs", "path_double_slash": "//net/x",
        "path_space_after_slash": "/ x", "path_tmp_inside": "see /tmp/x", "path_dash_before": "a-/tmp/x",
        "path_word_before": "a/tmp/x", "path_unicode_word_before": "\u00e9/tmp/x", "path_file_url": "a file://x",
        "path_tilde": "at ~/x", "path_tilde_user": "at ~user.name/x", "path_tilde_no_slash": "~user",
        "path_tilde_digit": "~1/x", "path_windows": "C:\\x", "path_windows_after_letter": "aC:\\x",
        "path_windows_after_dot": ".C:\\x", "path_var_folders": "(/var/folders/x)", "path_var": "a /var/x",
        "path_private": "x /private/y", "path_volumes_no_slash": "a /Volumes", "path_unicode_space": "/\u2003x",
        "path_vt": "/\x0bx", "path_fs": "/\x1cx", "path_newline_before": "a\n/home/x", "plain": "loss is nan",
    }
    for name, text in paths.items():
        out[name] = with_data(14, message=text)
        out[name + "_as_key"] = with_data(0, environment={text: 1})
    return out


def python_verdict(path: Path) -> dict:
    try:
        return {"events": len(read_events(path)), "error_line": None}
    except EventError as error:
        line = str(error).split(":")[0]
        return {"events": None, "error_line": int(line.removeprefix("line ")) if line.startswith("line ") else None}


def swift_verdicts(paths: list[Path]) -> list[dict]:
    result = subprocess.run([str(BINARY), "events", *map(str, paths)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return [{k: v for k, v in json.loads(line).items() if k != "error"} for line in result.stdout.splitlines()]


def compare(tmp_path: Path, logs: dict[str, bytes]) -> dict[str, dict]:
    paths = []
    for name, content in logs.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_bytes(content)
        paths.append(path)
    python = {p.stem: python_verdict(p) for p in paths}
    swift = dict(zip((p.stem for p in paths), swift_verdicts(paths)))
    mismatches = {name: (python[name], swift[name]) for name in python if python[name] != swift[name]}
    assert not mismatches
    return python


def test_hand_written_cases_agree(tmp_path):
    verdicts = compare(tmp_path, cases())
    assert verdicts["good"] == {"events": 15, "error_line": None}
    assert verdicts["truncated_tail"]["error_line"] == 15
    assert verdicts["depth_32"]["events"] == 15 and verdicts["depth_33"]["error_line"] == 1
    assert verdicts["path_users"]["error_line"] == 15 and verdicts["plain"]["events"] == 15
    accepted = {name for name, v in verdicts.items() if v["error_line"] is None}
    assert {"crlf", "spaces", "time_leap", "max_int", "escaped_pair", "accuracy_int", "samples_per_s_null",
            "path_dash_before", "path_word_before", "path_unicode_word_before", "path_tilde_no_slash",
            "path_windows_after_letter", "path_var", "path_volumes_no_slash"} <= accepted


MUTATIONS = [None, True, False, 0, 1, -1, 2, 0.5, -0.5, 1.0, "", "x", "/Users/x", [], {}, [""], 10**20]


def mutate(rng: random.Random) -> bytes:
    records = full_log()
    choice = rng.randrange(6)
    if choice == 0:  # a payload value
        record = rng.choice(records)
        key = rng.choice(sorted(record["data"]))
        record["data"][key] = rng.choice(MUTATIONS)
    elif choice == 1:  # an envelope value
        record = rng.choice(records)
        record[rng.choice(sorted(record))] = rng.choice(MUTATIONS)
    elif choice == 2:  # remove or add a key
        record = rng.choice(records)["data"]
        if rng.random() < 0.5 and record:
            record.pop(rng.choice(sorted(record)))
        else:
            record[rng.choice(["x", "loss", "epoch"])] = 1
    elif choice == 3:  # reorder, drop or repeat lines
        i, j = rng.randrange(len(records)), rng.randrange(len(records))
        if rng.random() < 0.5:
            records[i], records[j] = records[j], records[i]
        else:
            records.insert(i, records[j])
        if rng.random() < 0.3:
            records.pop(rng.randrange(len(records)))
    content = dump(records)
    if choice == 4:  # a byte
        position = rng.randrange(len(content))
        content = content[:position] + bytes([rng.randrange(256)]) + content[position + 1:]
    elif choice == 5:  # cut
        content = content[: rng.randrange(len(content) + 1)]
    return content


def test_random_mutations_agree(tmp_path):
    rng = random.Random(20261214)
    verdicts = compare(tmp_path, {f"m{k:03d}": mutate(rng) for k in range(400)})
    errors = sum(v["error_line"] is not None for v in verdicts.values())
    assert 200 < errors < 400  # most mutations break the log, some do not
