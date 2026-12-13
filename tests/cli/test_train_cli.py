"""The `python -m nnlab.train` entry point: arguments, exit codes, runs, resumes, failures.

Runs happen in a temporary working directory with a tiny synthetic configuration
(60 samples, 6 batches per epoch). Signals are sent to this process with
`signal.raise_signal` from inside a training step, as Ctrl-C would arrive.
"""

import io
import json
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import nnlab.train as cli
from nnlab.training.checkpoint import read_checkpoint
from nnlab.training.errors import NonFiniteError
from nnlab.training.events import EventType, read_events

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

CONFIG = {
    "schema_version": 1, "seed": 3, "data_seed": 11, "run_name": "cli",
    "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4, "num_classes": 3,
             "noise": 0.5, "separation": 3.0},
    "model": {"layer_sizes": [4, 8, 3]},
    "optimizer": {"name": "adam", "learning_rate": 0.01},
    "training": {"epochs": 4, "batch_size": 8, "eval_batch_size": 4},
    "checkpoint": {"root_dir": "runs"},
}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_config(path: Path, **changes) -> Path:
    config = json.loads(json.dumps(CONFIG))
    for dotted, value in changes.items():
        *parents, key = dotted.split("__")
        target = config
        for parent in parents:
            target = target[parent]
        target[key] = value
    path.write_text(json.dumps(config))
    return path


class Result:
    def __init__(self, code, out, err):
        self.code, self.out, self.err = code, out, err

    @property
    def text(self):
        return self.out + self.err


def run_cli(*argv) -> Result:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main([str(a) for a in argv], out=out, err=err)
    return Result(code, out.getvalue(), err.getvalue())


def only_run(root: Path) -> Path:
    runs = sorted(p for p in (root / "runs").iterdir())
    assert len(runs) == 1
    return runs[0]


def manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


class Wrapped:
    """A real NumPy backend that sends SIGINT or fails after given training steps.

    `signal_at` lists steps; a step listed twice gets two signals, like Ctrl-C pressed
    twice during one long step.
    """

    def __init__(self, inner, *, signal_at=(), fail_at=None):
        self.inner, self.signal_at, self.fail_at, self.steps = inner, list(signal_at), fail_at, 0
        self.name = inner.name

    @property
    def learning_rate(self):
        return self.inner.learning_rate

    def describe(self):
        return self.inner.describe()

    def train_step(self, x, y):
        self.steps += 1
        if self.steps == self.fail_at:
            raise NonFiniteError("non-finite parameter: model.W1")
        result = self.inner.train_step(x, y)
        for _ in range(self.signal_at.count(self.steps)):
            signal.raise_signal(signal.SIGINT)
        return result

    def eval_mode(self):
        return self.inner.eval_mode()

    def eval_batch(self, x, y):
        return self.inner.eval_batch(x, y)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, state):
        self.inner.load_state_dict(state)


def wrap_backend(monkeypatch, **options):
    real = cli._make_backend
    monkeypatch.setattr(cli, "_make_backend", lambda config: Wrapped(real(config), **options))


@pytest.fixture
def closed_sinks(monkeypatch):
    """Record every JsonlFileSink the CLI opens and whether it was closed."""
    from nnlab.training import events

    opened = []

    class Recording(events.JsonlFileSink):
        def __init__(self, path):
            super().__init__(path)
            opened.append(self)

    monkeypatch.setattr(events, "JsonlFileSink", Recording)
    return opened


def assert_all_closed(opened):
    assert opened and all(sink._file.closed for sink in opened)


# --- import and arguments -------------------------------------------------------


def test_importing_the_cli_trains_nothing_and_loads_no_numpy(tmp_path):
    code = ("import os, sys; before = dict(os.environ); import nnlab.train; "
            "print('numpy' in sys.modules, dict(os.environ) == before, os.listdir('.'))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=tmp_path, timeout=60,
                            env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"})
    assert result.stdout.strip() == "False True []"


def test_help(capsys):
    assert cli.main(["--help"]) == 0
    text = capsys.readouterr().out
    assert "--config" in text and "--resume" in text and "exit codes" in text


@pytest.mark.parametrize("argv, match", [
    ([], "the following arguments are required: --config"),
    (["--config", "x.json", "--epochs", "3"], "unrecognized arguments: --epochs 3"),
    (["--conf", "x.json"], "required: --config"),  # no abbreviations
    (["--config"], "expected one argument"),
    (["--config", "x.json", "--recover-event-log"], "--recover-event-log needs --resume"),
])
def test_usage_errors(workdir, argv, match):
    result = run_cli(*argv)
    assert result.code == cli.EXIT_USAGE
    assert match in result.err
    assert list(workdir.iterdir()) == []


def test_missing_config_file(workdir):
    result = run_cli("--config", workdir / "missing.json")
    assert result.code == cli.EXIT_CONFIG
    assert "configuration file not found" in result.err
    assert str(workdir) not in result.text  # no private path in the output


@pytest.mark.parametrize("content, match", [
    ("{not json", "not valid JSON"),
    (json.dumps({**CONFIG, "unexpected": 1}), "unknown key"),
    (json.dumps({**CONFIG, "seed": -1}), "seed must be >= 0"),
    (json.dumps({**CONFIG, "model": {"layer_sizes": [5, 8, 3]}}), "must equal data.num_features"),
])
def test_invalid_configuration(workdir, content, match):
    (workdir / "bad.json").write_text(content)
    result = run_cli("--config", "bad.json")
    assert result.code == cli.EXIT_CONFIG
    assert match in result.err
    assert not (workdir / "runs").exists()  # nothing created before validation


# --- a complete run --------------------------------------------------------------------


def test_successful_run_creates_a_complete_run_directory(workdir, closed_sinks):
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_OK, result.err
    run_dir = only_run(workdir)
    assert sorted(p.name for p in run_dir.iterdir()) == [".lock", "checkpoints", "events.jsonl",
                                                       "manifest.json"]
    data = manifest(run_dir)
    events = read_events(run_dir / "events.jsonl")
    latest = read_checkpoint(run_dir / "checkpoints/latest.npz")
    assert data["status"] == "completed" and data["epochs_completed"] == 4
    assert data["checkpoints"]["latest"] == {"path": "checkpoints/latest.npz", "epoch": 4}
    assert data["last_checkpoint_epoch"] == latest.epochs_completed == 4
    assert data["run_id"] == run_dir.name == events[0].run_id == latest.run_id
    assert events[-1].type == EventType.TRAINING_COMPLETED
    assert data["best_epoch"] == events[-1].data["best_epoch"] == latest.selector["best_epoch"]
    assert f"run directory    runs/{run_dir.name}" in result.out
    assert "completed: 4/4 epochs" in result.out
    assert str(workdir) not in result.text
    assert_all_closed(closed_sinks)


def test_quiet_run_prints_no_epoch_lines(workdir):
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json", "--quiet")
    assert result.code == 0 and "epoch 1/4" not in result.out and "completed:" in result.out


def test_absolute_root_dir_is_not_printed(workdir):
    write_config(workdir / "c.json", checkpoint__root_dir=str(workdir / "runs"))
    result = run_cli("--config", workdir / "c.json")
    assert result.code == 0
    assert str(workdir) not in result.text
    assert "<checkpoint.root_dir>/" in result.out and '"root_dir": "<path>"' in result.out


def test_checkpoints_disabled_still_records_the_run(workdir):
    write_config(workdir / "c.json", checkpoint__enabled=False)
    assert run_cli("--config", "c.json").code == 0
    run_dir = only_run(workdir)
    assert not (run_dir / "checkpoints").exists()
    assert manifest(run_dir)["last_checkpoint_epoch"] is None
    result = run_cli("--config", "c.json", "--resume", run_dir)
    assert result.code == cli.EXIT_REJECTED and "no checkpoints/latest.npz" in result.err


# --- interruption, abort, failure --------------------------------------------------------


def test_first_signal_stops_cooperatively_and_the_run_resumes_identically(workdir, monkeypatch,
                                                                         closed_sinks):
    write_config(workdir / "c.json")
    assert run_cli("--config", "c.json", "--quiet").code == 0
    reference = read_checkpoint(only_run(workdir) / "checkpoints/latest.npz")
    for path in (workdir / "runs").iterdir():
        path.rename(workdir / f"reference-{path.name}")

    wrap_backend(monkeypatch, signal_at=[9])  # epoch 2, batch 3
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_INTERRUPTED
    assert "SIGINT received: stopping at the next batch boundary" in result.err
    assert "the partial epoch was rolled back" in result.out
    run_dir = only_run(workdir)
    assert manifest(run_dir)["status"] == "interrupted"
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 1
    assert read_events(run_dir / "events.jsonl")[-1].data == {
        "epoch": 1, "step": 6, "last_checkpoint_epoch": 1, "abort": False}
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # restored

    monkeypatch.undo()
    monkeypatch.chdir(workdir)
    resumed = run_cli("--config", "c.json", "--resume", run_dir)
    assert resumed.code == cli.EXIT_OK, resumed.err
    final = read_checkpoint(run_dir / "checkpoints/latest.npz")
    for name, array in reference.state.arrays.items():
        assert final.state.arrays[name].tobytes() == array.tobytes()
    assert final.selector == reference.selector and final.step == reference.step
    data = manifest(run_dir)
    assert [(s["status"], s["from_epoch"], s["bit_exact_basis"]) for s in data["sessions"]] == [
        ("interrupted", 0, None), ("completed", 1, True)]
    assert "bit-identical continuation expected" in resumed.out


def test_second_signal_aborts(workdir, monkeypatch, closed_sinks):
    write_config(workdir / "c.json")
    wrap_backend(monkeypatch, signal_at=[9, 9])
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_ABORTED
    assert "aborted" in result.err
    run_dir = only_run(workdir)
    data = manifest(run_dir)
    assert data["status"] == "aborted"
    assert data["sessions"][0]["outcome"]["error_type"] == "KeyboardInterrupt"
    last = read_events(run_dir / "events.jsonl")[-1]
    assert last.type == EventType.TRAINING_INTERRUPTED and last.data["abort"] is True
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 1
    assert_all_closed(closed_sinks)
    monkeypatch.undo()
    monkeypatch.chdir(workdir)
    # Lock released, run resumable from the last complete epoch.
    assert run_cli("--config", "c.json", "--resume", run_dir, "--quiet").code == cli.EXIT_OK


def test_training_failure(workdir, monkeypatch, closed_sinks):
    write_config(workdir / "c.json")
    wrap_backend(monkeypatch, fail_at=15)
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_FAILED
    assert "training failed during train at epoch 3, step 14: non-finite parameter" in result.err
    run_dir = only_run(workdir)
    data = manifest(run_dir)
    assert data["status"] == "failed"
    assert data["sessions"][0]["outcome"] == {
        "error_type": "NonFiniteError", "message": "non-finite parameter: model.W1",
        "phase": "train", "epoch": 3, "step": 14}
    assert data["last_checkpoint_epoch"] == 2
    assert read_events(run_dir / "events.jsonl")[-1].type == EventType.TRAINING_FAILED
    assert_all_closed(closed_sinks)


def test_event_sink_failure_is_never_reported_as_success(workdir, monkeypatch):
    from nnlab.training import events

    real_write = events.JsonlFileSink.write

    def failing_write(self, event):
        if event.type == EventType.EPOCH_COMPLETED and event.data["epoch"] == 2:
            raise events.EventIOError("disk full")
        real_write(self, event)

    monkeypatch.setattr(events.JsonlFileSink, "write", failing_write)
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_FAILED and "disk full" in result.err
    assert manifest(only_run(workdir))["status"] == "failed"


def test_sink_close_failure_turns_success_into_failure(workdir, monkeypatch):
    from nnlab.training import events

    def failing_close(self):
        self._file.close()
        raise events.EventIOError("could not close the event log: I/O error")

    monkeypatch.setattr(events.JsonlFileSink, "close", failing_close)
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_FAILED
    assert "could not close JsonlFileSink" in result.err


def test_internal_errors_are_reported_not_hidden(workdir, monkeypatch):
    def broken(config):
        raise RuntimeError("something unexpected in /Users/somebody/project")

    monkeypatch.setattr(cli, "_make_backend", broken)
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_INTERNAL
    assert "internal error: RuntimeError: something unexpected in <path>" in result.err
    assert "somebody" not in result.text


# --- resume -------------------------------------------------------------------------------


@pytest.fixture
def interrupted_run(workdir, monkeypatch):
    """A run stopped cooperatively after epoch 2 (4 epochs configured)."""
    write_config(workdir / "c.json")
    wrap_backend(monkeypatch, signal_at=[12])
    assert run_cli("--config", "c.json", "--quiet").code == cli.EXIT_INTERRUPTED
    monkeypatch.undo()
    monkeypatch.chdir(workdir)
    return only_run(workdir)


@pytest.mark.parametrize("target, match", [
    ("nowhere", "no manifest.json"),
    (".", "no manifest.json"),
])
def test_invalid_resume_targets(workdir, target, match):
    write_config(workdir / "c.json")
    result = run_cli("--config", "c.json", "--resume", target)
    assert result.code == cli.EXIT_REJECTED and match in result.err


def test_corrupted_checkpoint_is_rejected_and_the_run_unchanged(interrupted_run):
    path = interrupted_run / "checkpoints/latest.npz"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    before = (interrupted_run / "manifest.json").read_bytes()
    result = run_cli("--config", "c.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_REJECTED and "invalid run" in result.err
    assert (interrupted_run / "manifest.json").read_bytes() == before


def test_hard_incompatibility_is_an_error_not_a_warning(interrupted_run, workdir):
    write_config(workdir / "other.json", optimizer__learning_rate=0.02)
    before = (interrupted_run / "events.jsonl").read_bytes()
    result = run_cli("--config", "other.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_REJECTED
    assert "cannot resume (incompatible): trajectory_hash differs" in result.err
    assert "warning:" not in result.err
    assert (interrupted_run / "events.jsonl").read_bytes() == before


def test_mismatched_dataset_is_rejected(interrupted_run, workdir):
    write_config(workdir / "other.json", data_seed=12)  # other data (and trajectory)
    result = run_cli("--config", "other.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_REJECTED and "incompatible" in result.err


def test_environment_differences_are_shown_and_never_called_bit_exact(interrupted_run, monkeypatch):
    import nnlab.training.checkpoint as ckpt
    import nnlab.training.environment as environment

    real = environment.describe_environment

    def changed():
        data = real()
        data["numpy"] = "9.9.9"
        data["thread_variables"]["OMP_NUM_THREADS"] = "1"
        return data

    monkeypatch.setattr(environment, "describe_environment", changed)
    monkeypatch.setattr(ckpt, "describe_environment", changed)
    result = run_cli("--config", "c.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_OK, result.err
    assert "continuation is NOT expected to be bit-identical" in result.err
    assert "numpy: '2.4" in result.err and "-> '9.9.9'" in result.err
    assert "thread_variables.OMP_NUM_THREADS" in result.err
    assert "warning: EnvironmentChangedWarning:" in result.err  # the trainer's own warning
    assert "bit-identical continuation expected" not in result.out
    session = manifest(interrupted_run)["sessions"][-1]
    assert session["bit_exact_basis"] is False and len(session["environment_differences"]) == 2


def test_incompatible_validate_every_extension(workdir):
    write_config(workdir / "c.json", training__epochs=3, training__validate_every=2)
    assert run_cli("--config", "c.json", "--quiet").code == 0
    run_dir = only_run(workdir)
    write_config(workdir / "longer.json", training__epochs=6, training__validate_every=2)
    result = run_cli("--config", "longer.json", "--resume", run_dir)
    assert result.code == cli.EXIT_REJECTED
    assert "epoch(s) [3] were validated only because" in result.err


def test_compatible_extension(workdir):
    write_config(workdir / "c.json", training__epochs=4, training__validate_every=2)
    assert run_cli("--config", "c.json", "--quiet").code == 0
    run_dir = only_run(workdir)
    write_config(workdir / "longer.json", training__epochs=6, training__validate_every=2)
    result = run_cli("--config", "longer.json", "--resume", run_dir, "--quiet")
    assert result.code == cli.EXIT_OK, result.err
    assert "changed settings training.epochs" in result.out
    data = manifest(run_dir)
    assert data["epochs_completed"] == 6 and data["config"]["training"]["epochs"] == 6
    assert data["sessions"][-1]["changed_settings"] == ["training.epochs"]


def test_completed_run_without_more_epochs_is_rejected(workdir):
    write_config(workdir / "c.json")
    assert run_cli("--config", "c.json", "--quiet").code == 0
    result = run_cli("--config", "c.json", "--resume", only_run(workdir))
    assert result.code == cli.EXIT_REJECTED and "raise training.epochs" in result.err


def test_run_in_use_is_rejected(interrupted_run):
    from nnlab.training.runs import RunDirectory

    with RunDirectory.open(interrupted_run):
        result = run_cli("--config", "c.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_REJECTED and "in use by another process" in result.err


# --- damaged event log -----------------------------------------------------------------------


def damage_log(run_dir: Path) -> bytes:
    path = run_dir / "events.jsonl"
    data = path.read_bytes()
    damaged = data[:-1] + b"\n" + b'{"data":{"epoch":3,"num_ba'  # an unfinished record
    path.write_bytes(damaged)
    return damaged


def test_unfinished_last_record_needs_explicit_recovery(interrupted_run):
    damaged = damage_log(interrupted_run)
    result = run_cli("--config", "c.json", "--resume", interrupted_run)
    assert result.code == cli.EXIT_REJECTED
    assert "--recover-event-log" in result.err
    assert (interrupted_run / "events.jsonl").read_bytes() == damaged


def test_recovery_then_resume_continues_the_log(interrupted_run, closed_sinks):
    committed = (interrupted_run / "events.jsonl").read_bytes()
    damaged = damage_log(interrupted_run)
    result = run_cli("--config", "c.json", "--resume", interrupted_run, "--recover-event-log",
                     "--quiet")
    assert result.code == cli.EXIT_OK, result.err
    assert "event log recovered" in result.err
    preserved = [p for p in interrupted_run.iterdir() if ".damaged-" in p.name]
    assert len(preserved) == 1 and preserved[0].read_bytes() == damaged
    log = (interrupted_run / "events.jsonl").read_bytes()
    assert log.startswith(committed)
    events = read_events(interrupted_run / "events.jsonl")
    sessions = [e.session for e in events]
    assert sessions == sorted(sessions) and sessions[-1] == 2
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    recovery = manifest(interrupted_run)["sessions"][-1]["event_log_recovery"]
    assert recovery["preserved_as"] == preserved[0].name and recovery["discarded_bytes"] == 26
    assert_all_closed(closed_sinks)


def test_malformed_middle_line_is_never_recovered(interrupted_run):
    path = interrupted_run / "events.jsonl"
    lines = path.read_bytes().split(b"\n")
    lines[2] = lines[2][:30]
    path.write_bytes(b"\n".join(lines))
    result = run_cli("--config", "c.json", "--resume", interrupted_run, "--recover-event-log")
    assert result.code == cli.EXIT_REJECTED
    assert "cannot be recovered safely: line 3" in result.err
    assert not any(".damaged-" in p.name for p in interrupted_run.iterdir())


# --- the real entry point ---------------------------------------------------------------------


def test_python_dash_m_smoke_run_with_the_example_config(tmp_path):
    """The documented manual smoke test, end to end in a subprocess (about a second)."""
    config = REPO / "configs/synthetic_smoke.json"
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    result = subprocess.run([sys.executable, "-m", "nnlab.train", "--config", str(config)],
                            capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env)
    assert result.returncode == 0, result.stderr
    run_dir = next((tmp_path / "experiments/runs").iterdir())
    data = manifest(run_dir)
    assert data["status"] == "completed" and data["environment"]["thread_variables"] == {
        "VECLIB_MAXIMUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}
    assert str(tmp_path) not in result.stdout + result.stderr
    assert np.isfinite(data["best_value"])
