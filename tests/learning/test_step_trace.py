"""Training-step traces (Phase 4A): recording, bundles, verification, command line."""

import dataclasses
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

import nnlab.train as train_cli
from nnlab import steptrace
from nnlab.backends import numpy_steptrace
from nnlab.backends.numpy_steptrace import (
    RecordingError,
    exact_checks,
    record_step_trace,
    replay_checks,
)
from nnlab.learning import (
    StepTensor,
    StepTraceError,
    expected_tensors,
    read_step_trace,
    verify_step_trace,
    write_step_trace,
)
from nnlab.learning.bundle import TENSOR_FILE, TRACE_FILE, decode_step_trace, encode_step_trace

CONFIG = {
    "schema_version": 1, "seed": 3, "data_seed": 11, "run_name": "steps",
    "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4, "num_classes": 3,
             "noise": 0.5, "separation": 3.0},
    "model": {"layer_sizes": [4, 8, 6, 3]},
    "optimizer": {"name": "adam", "learning_rate": 0.01},
    "training": {"epochs": 3, "batch_size": 8, "eval_batch_size": 4},
    "checkpoint": {"root_dir": "runs"},
}


def _train(root: Path, **changes) -> Path:
    config = json.loads(json.dumps(CONFIG))
    for section, values in changes.items():
        config[section].update(values)
    config["checkpoint"]["root_dir"] = str(root / "runs")
    path = root / "config.json"
    path.write_text(json.dumps(config))
    code = train_cli.main(["--config", str(path), "--quiet"], out=io.StringIO(), err=io.StringIO())
    assert code == 0
    (run,) = (root / "runs").iterdir()
    return run


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A small real Adam run (42 training samples, 6 batches per epoch). Do not modify it."""
    return _train(tmp_path_factory.mktemp("adam"))


@pytest.fixture(scope="module")
def sgd_run(tmp_path_factory):
    return _train(tmp_path_factory.mktemp("sgd"), optimizer={"name": "sgd", "learning_rate": 0.1},
                  model={"dtype": "float64"}, training={"drop_last": True})


@pytest.fixture(scope="module")
def trace(run):
    """Eight steps from the initial weights: they cross from epoch 1 into epoch 2."""
    return record_step_trace(run, source="init", steps=8)


def _digests(directory: Path) -> dict[str, str]:
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


# --- recording ------------------------------------------------------------------------


def test_init_trace_follows_the_run_and_passes_every_check(run, trace):
    assert trace.source["kind"] == "init" and trace.in_run
    assert [(s.epoch, s.batch, s.global_step) for s in trace.steps] == \
        [(1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 4), (1, 5, 5), (1, 6, 6), (2, 1, 7), (2, 2, 8)]
    assert trace.dataset["train_size"] == 42 and trace.training["num_batches"] == 6
    assert [s.size for s in trace.steps[:6]] == [8, 8, 8, 8, 8, 2]
    assert [s.optimizer_t for s in trace.steps[:2]] == [(0, 1), (1, 2)]
    assert "m.W1.before" not in trace.steps[0].tensors       # Adam starts from zeros
    assert "m.W1.before" in trace.steps[1].tensors
    verification = verify_step_trace(trace)
    assert verification.passed and not verification.unchecked
    assert all(c.passed for c in exact_checks(trace))
    assert all(c.passed for c in replay_checks(trace, run))


def test_rows_select_the_batch_and_the_loss_decreases_on_it(trace):
    for step in trace.steps:
        assert len(set(step.rows)) == step.size
        assert step.loss_after < step.loss
    epoch_one = [r for s in trace.steps[:6] for r in s.rows]
    assert sorted(epoch_one) == list(range(trace.dataset["train_size"]))


@pytest.mark.parametrize("source", ["latest", "best"])
def test_checkpoint_sources_continue_after_the_checkpoint(run, source):
    trace = record_step_trace(run, source=source, steps=2)
    assert trace.source["checkpoint"] == f"checkpoints/{source}.npz"
    first = trace.steps[0]
    assert first.global_step == trace.source["step"] + 1
    assert (first.epoch, first.batch) == (trace.source["epochs_completed"] + 1, 1)
    assert trace.in_run == (trace.source["epochs_completed"] < 3)
    assert verify_step_trace(trace).passed
    assert all(c.passed for c in replay_checks(trace, run))


def test_sgd_float64_with_drop_last(sgd_run):
    trace = record_step_trace(sgd_run, source="latest", steps=6)
    assert trace.optimizer["name"] == "sgd" and trace.model["dtype"] == "float64"
    assert all(s.optimizer_t is None for s in trace.steps)
    assert all(s.size == 8 for s in trace.steps)             # the partial batch is dropped
    assert trace.training["num_batches"] == 5
    assert not any(name.startswith(("m.", "v.")) for name in trace.steps[0].tensors)
    names = [c.stage for c in verify_step_trace(trace).checks]
    assert "step 1.sgd.W1" in names
    assert verify_step_trace(trace).passed
    assert all(c.passed for c in exact_checks(trace) + replay_checks(trace, sgd_run))


def test_recording_changes_nothing_in_the_run(tmp_path):
    run = _train(tmp_path)
    before = _digests(run)
    record_step_trace(run, source="latest", steps=3)
    record_step_trace(run, source="init", steps=1)
    assert _digests(run) == before


class _SkewedMLP(numpy_steptrace.MLP):
    """Backward with a tiny error: only the recorder's mirror uses this class."""

    def backward(self, dlogits):
        grads = super().backward(dlogits)
        grads["W1"] = grads["W1"] * np.float32(1.001)
        return grads


def test_the_recorder_refuses_when_its_mirror_differs_from_the_backend(run, monkeypatch):
    monkeypatch.setattr(numpy_steptrace, "MLP", _SkewedMLP)
    with pytest.raises(RecordingError, match="mirrored .*W1 differs"):
        record_step_trace(run, source="init", steps=1)


@pytest.mark.parametrize("steps", [0, 33, True, 2.0])
def test_step_count_is_checked(run, steps):
    with pytest.raises(StepTraceError, match="steps"):
        record_step_trace(run, source="init", steps=steps)


def test_unknown_source_is_rejected(run):
    with pytest.raises(StepTraceError, match="source"):
        record_step_trace(run, source="epoch3", steps=1)


def test_replay_reports_a_changed_checkpoint(run, tmp_path):
    trace = record_step_trace(run, source="latest", steps=1)
    copy = tmp_path / "copy"
    import shutil

    shutil.copytree(run, copy)
    (copy / "checkpoints" / "latest.npz").write_bytes(
        (copy / "checkpoints" / "best.npz").read_bytes() + b"")
    if (copy / "checkpoints" / "best.npz").read_bytes() == (run / "checkpoints" / "latest.npz").read_bytes():
        pytest.skip("best and latest are the same file in this run")
    (check,) = replay_checks(trace, copy)
    assert check.passed is None and "not the file" in check.note


# --- contract and bundles ---------------------------------------------------------------


def test_expected_tensors_fix_names_shapes_and_dtypes(trace):
    step = trace.steps[1]
    expected = expected_tensors([4, 8, 6, 3], "adam", 1, 8, "float32")
    assert set(step.tensors) == set(expected)
    assert expected["dW2"] == ((8, 6), "float32") and expected["D2"] == ((8, 6), "float32")
    assert expected["y"] == ((8,), "int64") and "D3" not in expected


def test_tensors_are_read_only_copies(trace):
    with pytest.raises(ValueError):
        trace.steps[0].array("W1.before")[0, 0] = 1.0


def test_bundle_round_trip_is_byte_identical(trace, tmp_path):
    path = write_step_trace(trace, tmp_path)
    assert path.name == trace.trace_id
    loaded = read_step_trace(path)
    assert encode_step_trace(loaded) == encode_step_trace(trace)
    with pytest.raises(StepTraceError, match="already exists"):
        write_step_trace(trace, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [trace.trace_id]


def _tampered(trace, edit):
    header, blob = encode_step_trace(trace)
    data = json.loads(header)
    raw = bytearray(blob)
    edit(data, raw)
    return json.dumps(data).encode("ascii"), bytes(raw)


@pytest.mark.parametrize("edit, message", [
    (lambda d, b: d.update(extra=1), "exactly the keys"),
    (lambda d, b: d.update(version=2), "v1"),
    (lambda d, b: d["steps"][0]["tensors"]["D1"].update(availability="observed"), "derived"),
    (lambda d, b: d["steps"][0]["tensors"]["W1.after"]["summary"].update(l2=1.0), "summary"),
    (lambda d, b: d["steps"][0]["tensors"]["y"].update(dtype="int32"), "invalid dtype"),
    (lambda d, b: d["steps"][0]["tensors"]["y"].update(shape=[9]), "bytes do not fit"),
    (lambda d, b: d["steps"][0]["tensors"].pop("dW2"), "missing tensors"),
    (lambda d, b: d["steps"][1].update(global_step=9), "does not follow"),
    (lambda d, b: d["steps"][0].update(optimizer_t=[0, 2]), "optimizer_t"),
    (lambda d, b: d["source"].update(kind="best"), "keys"),
    (lambda d, b: d.update(run_id="/Users/someone/run"), "path"),
    (lambda d, b: d["steps"][0]["tensors"]["A1"]["storage"].update(offset=1), "aligned"),
    (lambda d, b: d["steps"][0]["tensors"]["A1"].update(
        {k: d["steps"][0]["tensors"]["Z1"][k] for k in ("storage", "sha256", "summary")}),
     "overlap"),
    (lambda d, b: b.__setitem__(slice(0, 4), b"\xff\xff\xff\xff"), "SHA-256"),
])
def test_reader_rejects_invalid_bundles(trace, edit, message):
    header, blob = _tampered(trace, edit)
    with pytest.raises(StepTraceError, match=message):
        decode_step_trace(header, blob)


def test_reader_rejects_duplicate_keys_and_nan(trace):
    header, blob = encode_step_trace(trace)
    with pytest.raises(StepTraceError, match="duplicate"):
        decode_step_trace(b'{"a":1,"a":2}', blob)
    with pytest.raises(StepTraceError, match="non-standard"):
        decode_step_trace(header.replace(b'"in_run":true', b'"in_run":NaN'), blob)


# --- verification catches faults where they happen -------------------------------------------


def _mutate(trace, step_index, name, change):
    steps = list(trace.steps)
    step = steps[step_index]
    data = np.array(step.array(name), copy=True)
    change(data)
    tensors = dict(step.tensors)
    tensors[name] = StepTensor(name, data)
    steps[step_index] = dataclasses.replace(step, tensors=tensors)
    return dataclasses.replace(trace, steps=tuple(steps))


def _bump(index=(0, 0), factor=1.01):
    def change(data):
        data[index] = data[index] * factor + (1e-3 if data[index] == 0 else 0)
    return change


@pytest.mark.parametrize("name, index, expected", [
    ("Z1", (0, 0), {"L1.linear", "L1.relu"}),
    ("A1", (0, 1), {"L1.relu", "L2.linear", "dW2"}),
    ("Z3", (0, 0), {"L3.linear", "loss.per_sample", "loss", "dlogits"}),
    ("dlogits", (0, 0), {"dlogits", "D2", "dW3", "db3"}),
    ("D1", (0, 0), {"D1", "dW1", "db1"}),
    ("dW2", (1, 1), {"dW2", "gradcheck.W2", "adam.m.W2", "adam.v.W2"}),
    ("db1", (0,), {"db1", "adam.m.b1", "adam.v.b1"}),
    ("m.W1.after", (0, 0), {"adam.m.W1", "adam.W1"}),
    ("v.b2.after", (0,), {"adam.v.b2", "adam.b2"}),
    ("W2.after", (0, 0), {"adam.W2", "delta.W2"}),
    ("W3.delta", (0, 0), {"delta.W3"}),
    ("loss_per_sample", (3,), {"loss.per_sample"}),
])
def test_a_fault_fails_the_checks_of_its_stage(trace, name, index, expected):
    clean = {c.stage for c in verify_step_trace(trace).checks if c.passed is False}
    assert not clean
    step = 1
    if name == "D1":
        mask_rows = np.nonzero(trace.steps[step].array("Z1") > 0)
        index = (int(mask_rows[0][0]), int(mask_rows[1][0]))
    if name == "Z1":
        z = trace.steps[step].array("Z1")
        index = tuple(int(i) for i in np.argwhere(z > 0)[0])
    if name == "A1":
        index = tuple(int(i) for i in np.argwhere(trace.steps[step].array("A1") > 0)[0])
    mutated = _mutate(trace, step, name, _bump(index, 1.5))
    failed = {c.stage.split(".", 1)[1] for c in verify_step_trace(mutated).failures
              if c.stage.startswith(f"step {step + 1}.")}
    assert expected <= failed, failed - expected


def test_a_changed_scalar_loss_fails(trace):
    steps = list(trace.steps)
    steps[0] = dataclasses.replace(steps[0], loss=steps[0].loss * 1.001)
    steps[2] = dataclasses.replace(steps[2], loss_after=steps[2].loss_after * 1.01)
    failed = {c.stage for c in verify_step_trace(dataclasses.replace(trace, steps=tuple(steps))).failures}
    assert failed == {"step 1.loss", "step 3.loss_after"}


def test_a_broken_chain_fails(trace):
    mutated = _mutate(trace, 3, "W1.before", _bump((0, 0), 1.0001))
    failed = {c.stage for c in verify_step_trace(mutated).failures}
    assert "step 4.chain" in failed


def test_exact_checks_and_replay_catch_a_tiny_change(run, trace):
    """One ulp in a gradient is within every rounding bound, but not bit-exact."""
    def one_ulp(data):
        data[0, 0] = np.nextafter(data[0, 0], np.float32(np.inf))
    mutated = _mutate(trace, 0, "dW1", one_ulp)
    assert not any(c.stage.endswith((".dW1", ".gradcheck.W1"))
                   for c in verify_step_trace(mutated).failures)
    failed = {c.stage for c in exact_checks(mutated) if c.passed is False}
    assert {"step 1.gradients.exact", "step 1.update.exact"} <= failed


def test_exact_checks_are_not_run_in_another_environment(trace):
    other = dataclasses.replace(trace, environment={**trace.environment, "numpy": "0.0"})
    (check,) = exact_checks(other)
    assert check.passed is None


# --- command line -----------------------------------------------------------------------


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = steptrace.main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_records_under_the_run_and_verifies(tmp_path):
    run = _train(tmp_path)
    code, out, err = _cli("record", "--run", str(run), "--source", "init", "--steps", "2")
    assert code == 0, err
    (bundle,) = (run / "step_traces").iterdir()
    assert "global step 1-2" in out and "passed" in out and "in run     yes" in out
    code, out, err = _cli("verify", str(bundle), "--run", str(run))
    assert code == 0 and "not checked" not in out
    code, out, _ = _cli("record", "--run", str(run), "--quiet")
    assert code == 0 and out.strip() == "<path>"     # a temporary path is user-specific
    assert len(list((run / "step_traces").iterdir())) == 2


def test_cli_rejects_and_fails_cleanly(tmp_path, run, monkeypatch):
    assert _cli("record")[0] == 2
    assert _cli("record", "--run", str(tmp_path / "missing"))[0] == 2
    assert _cli("record", "--run", str(run), "--steps", "40", "--out", str(tmp_path))[0] == 3
    (tmp_path / "broken").mkdir()
    assert _cli("verify", str(tmp_path / "broken"))[0] == 3
    monkeypatch.setattr(numpy_steptrace, "MLP", _SkewedMLP)
    out_dir = tmp_path / "out"
    code, _, err = _cli("record", "--run", str(run), "--source", "init", "--out", str(out_dir))
    assert code == 5 and "recording failed" in err
    assert not out_dir.exists()


def test_cli_does_not_write_a_trace_that_fails_a_check(run, tmp_path, monkeypatch):
    from nnlab.inference.verify import Check

    monkeypatch.setattr(numpy_steptrace, "replay_checks",
                        lambda trace, run, data_dir=None: [Check("replay", False, note="forced")])
    code, _, err = _cli("record", "--run", str(run), "--out", str(tmp_path / "out"))
    assert code == 5 and "FAILED     replay" in err and "nothing was written" in err
    assert not (tmp_path / "out").exists()


def test_files_written_hold_no_private_paths(tmp_path):
    run = _train(tmp_path)
    code, _, _ = _cli("record", "--run", str(run), "--steps", "1")
    (bundle,) = (run / "step_traces").iterdir()
    text = (bundle / TRACE_FILE).read_text()
    assert str(tmp_path) not in text and "/Users/" not in text
    assert (bundle / TENSOR_FILE).stat().st_size % 64 in range(64)
