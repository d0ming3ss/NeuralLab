"""Run directories and manifests: creation, validation, atomic updates, statuses, consistency."""

import dataclasses
import errno
import json
from datetime import datetime, timezone

import pytest
from trainer_fakes import ScriptedBackend, counting_clock, make_config, make_dataset

import nnlab.training.checkpoint as ckpt
from nnlab.backends import create_backend
from nnlab.training.checkpoint import CheckpointWriter, read_checkpoint
from nnlab.training.environment import describe_environment
from nnlab.training.events import EventSequencer, EventType, JsonlFileSink, read_events
from nnlab.training.runs import (
    ManifestSink,
    RunDirectory,
    RunError,
    new_run_id,
    validate_manifest,
)
from nnlab.training.trainer import DatasetSummary, StopToken, Trainer

FIXED = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)


def create(tmp_path, config=None, token="abc123"):
    config = make_config(epochs=3) if config is None else config
    return RunDirectory.create(tmp_path / "runs", config=config, dataset=make_dataset(config),
                               backend_description={"name": "scripted", "layer_sizes": [4, 8, 3]},
                               environment=describe_environment(), clock=lambda: FIXED,
                               token=token)


def manifest_on_disk(run):
    return json.loads((run.path / "manifest.json").read_text())


def train(run, config, backend=None, *, stop=None, previous=None, resume_from=None):
    """One session with the sinks the entry point uses: JSONL log first, then the manifest."""
    dataset = make_dataset(config)
    run.prepare_session(config=config, from_epoch=0 if resume_from is None else resume_from.epochs_completed)
    log = JsonlFileSink(run.events_path)
    try:
        trainer = Trainer(config, backend or ScriptedBackend(),
                          sequencer=EventSequencer(run.run_id, previous=previous),
                          sinks=(log, ManifestSink(run)), stop=stop, clock=counting_clock(),
                          checkpoints=CheckpointWriter(run.path), resume_from=resume_from)
        return trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
    finally:
        log.close()


# --- creation ------------------------------------------------------------------------


def test_run_id_format():
    assert new_run_id("smoke", FIXED, "0a1b2c") == "20261211T120000Z-smoke-0a1b2c"
    assert new_run_id(None, FIXED, "0a1b2c") == "20261211T120000Z-run-0a1b2c"
    assert len(new_run_id(None, FIXED)) == len("20261211T120000Z-run-") + 6


def test_create_makes_a_locked_directory_with_a_valid_manifest(tmp_path):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        assert run.path == tmp_path / "runs" / "20261211T120000Z-run-abc123"
        assert sorted(p.name for p in run.path.iterdir()) == [".lock", "manifest.json"]
        manifest = manifest_on_disk(run)
        assert validate_manifest(manifest, directory_name=run.path.name) == config
        assert manifest["status"] == "created" and manifest["sessions"] == []
        assert manifest["config_hash"] == config.config_hash()
        assert manifest["trajectory_hash"] == config.trajectory_hash()
        dataset = make_dataset(config)
        assert manifest["dataset"] == {
            "fingerprint": dataset.fingerprint, "sizes": {"train": 42, "val": 9, "test": 9},
            "provenance": dataset.provenance}
        assert manifest["checkpoints"] == {"latest": None, "best": None}


def test_existing_run_directory_is_never_reused(tmp_path):
    create(tmp_path).close()
    with pytest.raises(RunError, match="already exists"):
        create(tmp_path)


def test_private_root_dir_is_redacted_in_the_manifest(tmp_path):
    config = make_config(epochs=3)
    config = dataclasses.replace(config, checkpoint=dataclasses.replace(
        config.checkpoint, root_dir=str(tmp_path / "runs")))
    with create(tmp_path, config) as run:
        text = (run.path / "manifest.json").read_text()
        assert str(tmp_path) not in text and "/private" not in text
        manifest = json.loads(text)
        assert manifest["config"]["checkpoint"]["root_dir"] == "<path>"
        assert manifest["config_redactions"] == ["checkpoint.root_dir"]
        assert manifest["config_hash"] == config.config_hash()


# --- opening and validation -------------------------------------------------------------


def test_open_validates_and_locks(tmp_path):
    with create(tmp_path) as created:
        path = created.path
        with pytest.raises(RunError, match="in use by another process"):
            RunDirectory.open(path)  # the creator holds the lock
    with RunDirectory.open(path) as run:
        assert run.run_id == path.name
        with pytest.raises(RunError, match="in use by another process"):
            RunDirectory.open(path)
    RunDirectory.open(path).close()  # the lock is released on close


def test_open_needs_a_manifest(tmp_path):
    with pytest.raises(RunError, match="no manifest.json"):
        RunDirectory.open(tmp_path)


@pytest.mark.parametrize("change, match", [
    (lambda m: m.update(schema_version=2), "schema_version 2"),
    (lambda m: m.update(format="other"), "not an nnlab-run-manifest"),
    (lambda m: m.update(extra=1), "unknown"),
    (lambda m: m.pop("dataset"), "missing"),
    (lambda m: m.update(run_id="20261211T120000Z-run-ffffff"), "does not match the directory"),
    (lambda m: m.update(status="completed"), "last session's status"),
    (lambda m: m.update(trajectory_hash="sha256:" + "0" * 64), "trajectory_hash"),
    (lambda m: m["config"]["training"].update(epochs=9), "config_hash"),
    (lambda m: m["config"].update(seed=-1), "configuration is invalid"),
    (lambda m: m["seeds"].update(seed=99), "seeds"),
    (lambda m: m["dataset"].update(fingerprint="md5:x"), "fingerprint"),
    (lambda m: m.update(last_checkpoint_epoch=3), "last_checkpoint_epoch"),
    (lambda m: m["checkpoints"].update(latest={"path": "/Users/x/latest.npz", "epoch": 1}), "path"),
    (lambda m: m["environment"].update(home="/Users/somebody"), "absolute path"),
    (lambda m: m.update(created="yesterday"), "created"),
    (lambda m: m.update(best_epoch=1), "best_value"),
])
def test_invalid_manifests_are_rejected(tmp_path, change, match):
    run = create(tmp_path)
    run.close()
    manifest = manifest_on_disk(run)
    change(manifest)
    (run.path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RunError, match=match):
        RunDirectory.open(run.path)


@pytest.mark.parametrize("content", [b"", b"{not json", b'{"a": NaN}', b"\xff"])
def test_unreadable_manifests_are_rejected(tmp_path, content):
    run = create(tmp_path)
    run.close()
    (run.path / "manifest.json").write_bytes(content)
    with pytest.raises(RunError):
        RunDirectory.open(run.path)


# --- atomic updates ------------------------------------------------------------------------


def test_failed_manifest_update_keeps_the_previous_manifest(tmp_path, monkeypatch):
    with create(tmp_path) as run:
        before_disk = (run.path / "manifest.json").read_bytes()
        before_memory = run.manifest

        def fail(source, destination):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(ckpt, "_replace", fail)
        with pytest.raises(RunError, match="could not be written"):
            run.checkpoint_saved("latest", 1, "checkpoints/latest.npz")
        assert (run.path / "manifest.json").read_bytes() == before_disk
        assert run.manifest == before_memory
        assert sorted(p.name for p in run.path.iterdir()) == [".lock", "manifest.json"]


def test_an_update_that_would_make_the_manifest_invalid_is_not_written(tmp_path):
    with create(tmp_path) as run:
        before = (run.path / "manifest.json").read_bytes()
        with pytest.raises(RunError, match="path must be"):
            run.checkpoint_saved("latest", 1, "elsewhere/latest.npz")
        with pytest.raises(RunError, match="cannot end"):
            run.end_session(status="running", epochs_completed=0)
        with pytest.raises(RunError, match="no session is open"):
            run.end_session(status="completed", epochs_completed=0)
        assert (run.path / "manifest.json").read_bytes() == before


# --- lifecycle --------------------------------------------------------------------------------


def test_status_transitions_through_a_completed_session(tmp_path):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        statuses = []
        real = run._publish

        def spy(manifest):
            real(manifest)
            statuses.append(manifest["status"])

        run._publish = spy
        result = train(run, config)
        run.end_session(status=result.status, epochs_completed=result.epochs_completed,
                        best_epoch=result.best_epoch, best_value=result.best_value)
        manifest = manifest_on_disk(run)
    assert statuses[0] == "running" and statuses[-1] == "completed"
    assert set(statuses[:-1]) == {"running"}
    session = manifest["sessions"][0]
    assert (session["status"], session["from_epoch"], session["epochs_completed"]) == ("completed", 0, 3)
    assert session["ended"] is not None and session["outcome"] is None
    assert (manifest["epochs_completed"], manifest["best_epoch"]) == (3, result.best_epoch)


def test_manifest_checkpoints_match_the_files_and_the_event_log(tmp_path):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        result = train(run, config, ScriptedBackend(val_losses=[2.0, 1.0, 0.5, 1.5]))
        manifest = manifest_on_disk(run)
        events = read_events(run.events_path)
        latest = read_checkpoint(run.path / "checkpoints/latest.npz")
        best = read_checkpoint(run.path / "checkpoints/best.npz")
        run.check_consistency(latest, events)
    assert manifest["checkpoints"] == {
        "latest": {"path": "checkpoints/latest.npz", "epoch": latest.epochs_completed},
        "best": {"path": "checkpoints/best.npz", "epoch": best.epochs_completed}}
    assert (latest.epochs_completed, best.epochs_completed) == (3, 2)
    assert manifest["last_checkpoint_epoch"] == result.last_checkpoint_epoch == 3
    assert latest.run_id == manifest["run_id"] == events[0].run_id
    assert latest.trajectory_hash == manifest["trajectory_hash"]
    assert latest.dataset_fingerprint == manifest["dataset"]["fingerprint"]
    logged = [(e.data["kind"], e.data["epoch"]) for e in events if e.type == EventType.CHECKPOINT_SAVED]
    assert logged == [("best", 1), ("latest", 1), ("best", 2), ("latest", 2), ("latest", 3)]


def test_resumed_session_and_crash_reconciliation(tmp_path):
    config = make_config(epochs=4)
    with create(tmp_path, config) as run:
        # Session 1 "crashes": opened and checkpointed after epoch 2, never ended.
        sink_stop = StopToken()

        class StopAfter2:
            def write(self, event):
                if event.type == EventType.EPOCH_COMPLETED and event.data["epoch"] == 2:
                    sink_stop.request()

            def close(self):
                pass

        dataset = make_dataset(config)
        run.prepare_session(config=config, from_epoch=0)
        with JsonlFileSink(run.events_path) as log:
            Trainer(config, ScriptedBackend(), sequencer=EventSequencer(run.run_id),
                    sinks=(log, ManifestSink(run), StopAfter2()), stop=sink_stop,
                    checkpoints=CheckpointWriter(run.path)).fit(
                dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
        assert manifest_on_disk(run)["status"] == "running"  # never ended: looks crashed
    with RunDirectory.open(run.path) as reopened:
        events = read_events(reopened.events_path)
        checkpoint = read_checkpoint(reopened.checkpoint_path)
        reopened.check_consistency(checkpoint, events)
        notes = reopened.reconcile(events, checkpoint)
        assert notes == ["session 1 ended without being recorded: marked crashed"]
        manifest = manifest_on_disk(reopened)
        assert manifest["status"] == manifest["sessions"][0]["status"] == "crashed"
        result = train(reopened, config, previous=events[-1], resume_from=checkpoint)
        reopened.end_session(status=result.status, epochs_completed=result.epochs_completed,
                             best_epoch=result.best_epoch, best_value=result.best_value)
        manifest = manifest_on_disk(reopened)
    assert [(s["session"], s["status"], s["from_epoch"]) for s in manifest["sessions"]] == [
        (1, "crashed", 0), (2, "completed", 2)]
    assert manifest["status"] == "completed" and manifest["epochs_completed"] == 4


def test_session_only_in_the_event_log_is_reconstructed(tmp_path):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        run.prepare_session(config=config, from_epoch=0)
        dataset = make_dataset(config)
        # The manifest sink is missing: as if the process died before recording the session.
        with JsonlFileSink(run.events_path) as log:
            Trainer(config, ScriptedBackend(), sequencer=EventSequencer(run.run_id),
                    sinks=(log,), checkpoints=CheckpointWriter(run.path)).fit(
                dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
        events = read_events(run.events_path)
        checkpoint = read_checkpoint(run.checkpoint_path)
        run.check_consistency(checkpoint, events)
        notes = run.reconcile(events, checkpoint)
        manifest = manifest_on_disk(run)
    assert len(notes) == 2
    session = manifest["sessions"][0]
    assert (session["status"], session["reconstructed"], session["config_hash"]) == ("crashed", True, None)
    assert manifest["checkpoints"]["latest"] == {"path": "checkpoints/latest.npz", "epoch": 3}


def test_failed_and_interrupted_sessions_record_their_outcome(tmp_path):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        run.prepare_session(config=config, from_epoch=0)
        from nnlab.training.events import Event
        opening = EventSequencer(run.run_id).create(EventType.RUN_STARTED, {
            "config": {}, "seeds": {}, "environment": {}, "backend": {},
            "dataset": {"fingerprint": "sha256:" + "0" * 64,
                        "sizes": {"train": 1, "val": 1, "test": 1}}})
        assert isinstance(opening, Event)
        run.session_opened(opening)
        run.end_session(status="failed", epochs_completed=None, outcome={
            "error_type": "NonFiniteError", "message": "non-finite parameter: model.W1",
            "phase": "train", "epoch": 2, "step": 9})
        manifest = manifest_on_disk(run)
    assert manifest["status"] == "failed"
    assert manifest["sessions"][0]["outcome"]["error_type"] == "NonFiniteError"
    assert manifest["epochs_completed"] == 0  # unknown after a failure: the last known value stays


@pytest.mark.parametrize("problem, match", [
    ("other_checkpoint_run", "belongs to run"),
    ("manifest_ahead", "lists latest at epoch"),
    ("log_ahead", "event log last recorded"),
    ("missing_checkpoint", "missing"),
])
def test_inconsistencies_between_manifest_log_and_checkpoint(tmp_path, problem, match):
    config = make_config(epochs=3)
    with create(tmp_path, config) as run:
        train(run, config)
        events = list(read_events(run.events_path))
        checkpoint = read_checkpoint(run.checkpoint_path)
        if problem == "other_checkpoint_run":
            checkpoint = dataclasses.replace(checkpoint, run_id="someone-else")
        elif problem == "manifest_ahead":
            run.checkpoint_saved("latest", 9, "checkpoints/latest.npz")
        elif problem == "log_ahead":
            events.append(events[-1].__class__(
                run_id=events[-1].run_id, session=events[-1].session, seq=events[-1].seq + 1,
                time=events[-1].time, elapsed_s=0.0, type=EventType.CHECKPOINT_SAVED,
                data={"kind": "latest", "epoch": 5, "path": "checkpoints/latest.npz",
                      "bytes": 1, "duration_s": 0.0}))
        else:
            checkpoint = None
        with pytest.raises(RunError, match=match):
            run.check_consistency(checkpoint, events)


def test_real_backend_run_keeps_manifest_and_checkpoint_in_step(tmp_path):
    config = make_config(epochs=2)
    with create(tmp_path, config) as run:
        result = train(run, config, create_backend(config))
        run.end_session(status=result.status, epochs_completed=result.epochs_completed,
                        best_epoch=result.best_epoch, best_value=result.best_value)
        run.check_consistency(read_checkpoint(run.checkpoint_path), read_events(run.events_path))
    assert manifest_on_disk(run)["best_value"] == result.best_value
