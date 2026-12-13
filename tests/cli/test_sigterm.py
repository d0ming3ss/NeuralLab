"""SIGTERM handling of `python -m nnlab.train`.

The CLI installs one handler for SIGINT and SIGTERM around `Trainer.fit()`:
the first signal requests a cooperative stop (StopToken), any further one raises
KeyboardInterrupt (abort). These tests check SIGTERM specifically:

- in-process, with `signal.raise_signal(SIGTERM)` sent from inside a training
  step (deterministic, detailed assertions);
- in a real subprocess, with the parent delivering SIGTERM by `os.kill` while
  the child is held inside a training step.

Tiny synthetic data only (60 samples, 6 batches per epoch, 4 epochs).
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from test_train_cli import (  # shared CLI test helpers and fixtures
    SRC,
    assert_all_closed,
    closed_sinks,  # noqa: F401 - fixture
    manifest,
    only_run,
    run_cli,
    workdir,  # noqa: F401 - fixture
    write_config,
)

import nnlab.train as cli
from nnlab.training.checkpoint import read_checkpoint, stale_temporaries
from nnlab.training.events import EventType, read_events
from nnlab.training.runs import RunDirectory

if not hasattr(signal, "SIGTERM") or sys.platform == "win32":  # pragma: no cover
    pytest.skip("POSIX signals only", allow_module_level=True)


class Signalling:
    """A real NumPy backend that sends signals to this process after given steps.

    `plan` maps a step number to the signals sent right after that step, in order.
    Refuses to send SIGTERM unless a Python handler is installed, so a broken
    handler fails the test instead of killing the test process.
    """

    def __init__(self, inner, plan):
        self.inner, self.plan, self.steps = inner, plan, 0
        self.name = inner.name

    @property
    def learning_rate(self):
        return self.inner.learning_rate

    def describe(self):
        return self.inner.describe()

    def train_step(self, x, y):
        self.steps += 1
        result = self.inner.train_step(x, y)
        for signum in self.plan.get(self.steps, ()):
            handler = signal.getsignal(signum)
            assert callable(handler), f"no Python handler for {signal.Signals(signum).name}"
            signal.raise_signal(signum)
        return result

    def eval_mode(self):
        return self.inner.eval_mode()

    def eval_batch(self, x, y):
        return self.inner.eval_batch(x, y)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, state):
        self.inner.load_state_dict(state)


def send_signals(monkeypatch, plan):
    real = cli._make_backend
    monkeypatch.setattr(cli, "_make_backend", lambda config: Signalling(real(config), plan))


def reference_state(workdir):
    """latest.npz of an uninterrupted 4-epoch run, moved out of the runs directory."""
    assert run_cli("--config", "c.json", "--quiet").code == cli.EXIT_OK
    run_dir = only_run(workdir)
    checkpoint = read_checkpoint(run_dir / "checkpoints/latest.npz")
    run_dir.rename(workdir / "reference")
    return checkpoint


def assert_same_final_state(checkpoint, reference):
    assert set(checkpoint.state.arrays) == set(reference.state.arrays)
    for name, array in reference.state.arrays.items():
        assert checkpoint.state.arrays[name].tobytes() == array.tobytes(), name
    assert checkpoint.state.meta["optimizer"]["t"] == reference.state.meta["optimizer"]["t"]
    assert checkpoint.selector == reference.selector
    assert (checkpoint.step, checkpoint.samples_seen) == (reference.step, reference.samples_seen)


def assert_lock_released(run_dir):
    with RunDirectory.open(run_dir) as reopened:  # raises "in use" if the lock were still held
        assert reopened.run_id == run_dir.name


# --- in-process ---------------------------------------------------------------------


def test_first_sigterm_mid_epoch_stops_rolls_back_and_resumes_identically(
        workdir, monkeypatch, closed_sinks):
    write_config(workdir / "c.json")
    reference = reference_state(workdir)
    before = signal.getsignal(signal.SIGTERM)

    send_signals(monkeypatch, {9: [signal.SIGTERM]})  # epoch 2, batch 3 of 6
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_INTERRUPTED, result.err
    assert "SIGTERM received: stopping at the next batch boundary" in result.err
    assert "interrupted after epoch 1 (the partial epoch was rolled back)" in result.out
    assert signal.getsignal(signal.SIGTERM) is before  # previous disposition restored

    run_dir = only_run(workdir)
    events = read_events(run_dir / "events.jsonl")
    # Steps 7-9 of epoch 2 ran, but nothing of epoch 2 survives: rollback to epoch 1.
    assert events[-1].type == EventType.TRAINING_INTERRUPTED
    assert events[-1].data == {"epoch": 1, "step": 6, "last_checkpoint_epoch": 1, "abort": False}
    assert [e.data["epoch"] for e in events if e.type == EventType.EPOCH_COMPLETED] == [1]
    latest = read_checkpoint(run_dir / "checkpoints/latest.npz")
    assert (latest.epochs_completed, latest.step, latest.status) == (1, 6, "running")
    assert stale_temporaries(run_dir / "checkpoints") == ()
    data = manifest(run_dir)
    assert data["status"] == "interrupted" and data["last_checkpoint_epoch"] == 1
    assert data["sessions"][0]["epochs_completed"] == 1
    assert_all_closed(closed_sinks)
    assert_lock_released(run_dir)

    monkeypatch.undo()
    monkeypatch.chdir(workdir)
    resumed = run_cli("--config", "c.json", "--resume", run_dir, "--quiet")
    assert resumed.code == cli.EXIT_OK, resumed.err
    assert_same_final_state(read_checkpoint(run_dir / "checkpoints/latest.npz"), reference)
    assert [(s["status"], s["from_epoch"]) for s in manifest(run_dir)["sessions"]] == [
        ("interrupted", 0), ("completed", 1)]
    assert_all_closed(closed_sinks)


def test_sigterm_in_the_last_batch_keeps_the_completed_epoch(workdir, monkeypatch):
    """No batch boundary follows the last batch: the epoch completes and is saved."""
    write_config(workdir / "c.json")
    send_signals(monkeypatch, {12: [signal.SIGTERM]})  # epoch 2, batch 6 of 6
    result = run_cli("--config", "c.json", "--quiet")
    assert result.code == cli.EXIT_INTERRUPTED
    assert "interrupted after epoch 2 (stopped at an epoch boundary)" in result.out
    run_dir = only_run(workdir)
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 2
    assert read_events(run_dir / "events.jsonl")[-1].data == {
        "epoch": 2, "step": 12, "last_checkpoint_epoch": 2, "abort": False}


@pytest.mark.parametrize("signals", [
    [signal.SIGTERM, signal.SIGTERM],
    [signal.SIGINT, signal.SIGTERM],
    [signal.SIGTERM, signal.SIGINT],
], ids=["TERM-TERM", "INT-TERM", "TERM-INT"])
def test_second_termination_signal_aborts(workdir, monkeypatch, closed_sinks, signals):
    write_config(workdir / "c.json")
    before = signal.getsignal(signal.SIGTERM)
    send_signals(monkeypatch, {9: signals})  # both arrive during one step
    result = run_cli("--config", "c.json")
    assert result.code == cli.EXIT_ABORTED
    assert "aborted: the state may be half-updated" in result.err
    assert signal.getsignal(signal.SIGTERM) is before

    run_dir = only_run(workdir)
    last = read_events(run_dir / "events.jsonl")[-1]
    assert last.type == EventType.TRAINING_INTERRUPTED and last.data["abort"] is True
    assert last.data["last_checkpoint_epoch"] == 1
    data = manifest(run_dir)
    assert data["status"] == "aborted"
    assert data["sessions"][0]["outcome"]["error_type"] == "KeyboardInterrupt"
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 1
    assert stale_temporaries(run_dir / "checkpoints") == ()
    assert_all_closed(closed_sinks)
    assert_lock_released(run_dir)

    monkeypatch.undo()
    monkeypatch.chdir(workdir)
    assert run_cli("--config", "c.json", "--resume", run_dir, "--quiet").code == cli.EXIT_OK


def test_handlers_are_installed_only_while_training(workdir, monkeypatch):
    """Outside fit() the previous dispositions apply; during it both signals are handled."""
    seen = {}

    class Probe(Signalling):
        def train_step(self, x, y):
            seen.setdefault("term", signal.getsignal(signal.SIGTERM))
            seen.setdefault("int", signal.getsignal(signal.SIGINT))
            return super().train_step(x, y)

    real = cli._make_backend
    monkeypatch.setattr(cli, "_make_backend", lambda config: Probe(real(config), {}))
    write_config(workdir / "c.json", training__epochs=1)
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    assert run_cli("--config", "c.json", "--quiet").code == cli.EXIT_OK
    assert callable(seen["term"]) and seen["term"] == seen["int"]
    assert getattr(seen["term"], "__func__", None) is cli._Signals._handle
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


# --- a real process, SIGTERM delivered from outside ----------------------------------

CHILD = r"""
import os, sys, time
from pathlib import Path
import nnlab.train as cli

ready, go, hold_at = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
real = cli._make_backend

class Held:
    # Holds the process inside training step `hold_at` until `go` exists.
    def __init__(self, inner):
        self.inner, self.name, self.steps = inner, inner.name, 0
    @property
    def learning_rate(self):
        return self.inner.learning_rate
    def describe(self):
        return self.inner.describe()
    def train_step(self, x, y):
        self.steps += 1
        result = self.inner.train_step(x, y)
        if self.steps == hold_at:
            ready.write_text(str(os.getpid()))
            deadline = time.monotonic() + 30
            while not go.exists() and time.monotonic() < deadline:
                time.sleep(0.01)  # signals interrupt the sleep; their handler runs here
        return result
    def eval_mode(self):
        return self.inner.eval_mode()
    def eval_batch(self, x, y):
        return self.inner.eval_batch(x, y)
    def state_dict(self):
        return self.inner.state_dict()
    def load_state_dict(self, state):
        self.inner.load_state_dict(state)

cli._make_backend = lambda config: Held(real(config))
sys.exit(cli.main(sys.argv[4:]))
"""

ENV = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}


def wait_for(condition, what, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.01)


def start_held_run(workdir, hold_at):
    ready, go, err = workdir / "ready", workdir / "go", workdir / "stderr.txt"
    with open(err, "w") as stderr, open(workdir / "stdout.txt", "w") as stdout:
        child = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(ready), str(go), str(hold_at),
             "--config", "c.json", "--quiet"],
            cwd=workdir, env=ENV, stdout=stdout, stderr=stderr)
    wait_for(lambda: ready.exists() or child.poll() is not None, "the child to reach the step")
    assert child.poll() is None, err.read_text()
    assert int(ready.read_text()) == child.pid
    return child, go, err


def handled(child, err):
    """Wait until the child's handler reported the first SIGTERM; fail fast if it died instead."""
    wait_for(lambda: "SIGTERM received" in err.read_text() or child.poll() is not None,
             "the handler's message")
    assert child.poll() is None, f"the child exited with {child.returncode} instead of handling SIGTERM"


def resume_in_subprocess(workdir, run_dir):
    return subprocess.run(
        [sys.executable, "-m", "nnlab.train", "--config", "c.json", "--resume",
         str(run_dir.relative_to(workdir)), "--quiet"],
        cwd=workdir, env=ENV, capture_output=True, text=True, timeout=60)


def test_external_sigterm_to_a_real_process_stops_cooperatively(workdir):
    write_config(workdir / "c.json")
    reference = reference_state(workdir)

    child, go, err = start_held_run(workdir, hold_at=9)
    os.kill(child.pid, signal.SIGTERM)
    handled(child, err)
    go.write_text("")  # let the step finish; the stop is honoured at the next boundary
    assert child.wait(timeout=60) == cli.EXIT_INTERRUPTED, err.read_text()
    assert "Traceback" not in err.read_text()

    run_dir = only_run(workdir)
    assert manifest(run_dir)["status"] == "interrupted"
    assert read_events(run_dir / "events.jsonl")[-1].data == {
        "epoch": 1, "step": 6, "last_checkpoint_epoch": 1, "abort": False}
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 1
    assert_lock_released(run_dir)

    resumed = resume_in_subprocess(workdir, run_dir)
    assert resumed.returncode == cli.EXIT_OK, resumed.stderr
    assert_same_final_state(read_checkpoint(run_dir / "checkpoints/latest.npz"), reference)


def test_second_external_sigterm_aborts_a_real_process(workdir):
    write_config(workdir / "c.json")
    child, go, err = start_held_run(workdir, hold_at=9)
    os.kill(child.pid, signal.SIGTERM)
    # Wait until the first signal was handled; signals sent together could merge into one.
    handled(child, err)
    os.kill(child.pid, signal.SIGTERM)
    assert child.wait(timeout=60) == cli.EXIT_ABORTED, err.read_text()
    assert "aborted: the state may be half-updated" in err.read_text()

    run_dir = only_run(workdir)
    data = manifest(run_dir)
    assert data["status"] == "aborted"
    assert data["sessions"][0]["outcome"]["error_type"] == "KeyboardInterrupt"
    last = read_events(run_dir / "events.jsonl")[-1]
    assert last.type == EventType.TRAINING_INTERRUPTED and last.data["abort"] is True
    assert read_checkpoint(run_dir / "checkpoints/latest.npz").epochs_completed == 1
    assert_lock_released(run_dir)
    assert resume_in_subprocess(workdir, run_dir).returncode == cli.EXIT_OK
