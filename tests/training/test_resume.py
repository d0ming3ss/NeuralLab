"""Resuming at epoch boundaries: equivalence with uninterrupted training, restoration safety,
compatibility checks and the trainer's checkpoint lifecycle.

Data as in test_trainer: train 42 samples, 6 batches of 8 per epoch.
"""

import dataclasses
import shutil

import numpy as np
import pytest
from checkpoint_helpers import fit, state_bytes, without_durations
from trainer_fakes import ScriptedBackend, StopAt, make_config, make_dataset, make_sequencer

import nnlab.training.checkpoint as ckpt
from nnlab.backends import create_backend
from nnlab.backends.numpy_backend import NumpyBackend
from nnlab.training.checkpoint import (
    EnvironmentChangedWarning,
    check_resume,
    read_checkpoint,
)
from nnlab.training.environment import describe_environment
from nnlab.training.errors import ResumeMismatchError, TrainingError
from nnlab.training.events import Event, EventSequencer, EventType, MemorySink
from nnlab.training.seeding import RandomStreams
from nnlab.training.trainer import DatasetSummary, StopToken, Trainer

E = EventType


def next_session(events) -> EventSequencer:
    return EventSequencer("test-run", previous=events[-1])


def stop_after_epoch(epoch):
    """A stop requested when epoch `epoch` completes: honoured at boundary 2, after saving."""
    stop = StopToken()
    return stop, StopAt(stop, lambda e: e.type == E.EPOCH_COMPLETED and e.data["epoch"] == epoch)


def stop_in_epoch(epoch, batch):
    stop = StopToken()
    return stop, StopAt(stop, lambda e: e.type == E.BATCH_COMPLETED and e.data["epoch"] == epoch
                        and e.data["batch"] == batch)


def assert_same_final_state(a_backend, a_result, b_backend, b_result):
    assert state_bytes(a_backend.state_dict()) == state_bytes(b_backend.state_dict())
    assert without_durations(a_result.history) == without_durations(b_result.history)
    assert (a_result.best_epoch, a_result.best_value) == (b_result.best_epoch, b_result.best_value)
    assert (a_result.steps, a_result.samples_seen) == (b_result.steps, b_result.samples_seen)
    assert a_result.baseline == b_result.baseline


def assert_same_checkpoint_files(dir_a, dir_b):
    for kind in ("latest", "best"):
        a, b = (read_checkpoint(d / "checkpoints" / f"{kind}.npz") for d in (dir_a, dir_b))
        assert state_bytes(a.state) == state_bytes(b.state)
        assert a.epochs_completed == b.epochs_completed and a.selector == b.selector
        assert a.status == b.status


# --- resume equivalence (real NumPy backend) ---------------------------------------------


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_stop_at_epoch_k_then_resume_equals_uninterrupted(tmp_path, optimizer):
    """N = 5 epochs in one go == k = 2 epochs, checkpoint, fresh backend, 3 more epochs."""
    config = make_config(epochs=5, optimizer=optimizer)
    reference_dir, split_dir = tmp_path / "reference", tmp_path / "split"
    reference_dir.mkdir(), split_dir.mkdir()
    reference_backend = create_backend(config)
    reference, _, _ = fit(config, reference_backend, reference_dir)

    stop, sink = stop_after_epoch(2)
    first, events, _ = fit(config, create_backend(config), split_dir, stop=stop, extra_sinks=(sink,))
    assert first.status == "interrupted" and first.epochs_completed == 2
    checkpoint = read_checkpoint(split_dir / "checkpoints/latest.npz")
    assert checkpoint.epochs_completed == 2 and checkpoint.status == "running"

    resumed_backend = create_backend(config)  # fresh weights, overwritten from the checkpoint
    resumed, resumed_events, _ = fit(config, resumed_backend, split_dir,
                                     sequencer=next_session(events), resume_from=checkpoint)
    assert resumed.status == "completed" and resumed.epochs_completed == 5
    assert resumed.resume.bit_exact_basis and resumed.resume.environment_differences == ()
    assert resumed_events[0].type == E.RUN_RESUMED
    assert resumed_events[0].data == {"from_epoch": 2, "checkpoint": "checkpoints/latest.npz"}
    assert [d["epoch"] for d in (e.data for e in resumed_events if e.type == E.EPOCH_STARTED)] == [3, 4, 5]

    assert_same_final_state(reference_backend, reference, resumed_backend, resumed)
    assert_same_checkpoint_files(reference_dir, split_dir)


def test_shorter_run_extended_by_raising_epochs_continues_the_same_trajectory(tmp_path):
    """Train with epochs=2, then resume with epochs=5 (training.epochs may change)."""
    full = make_config(epochs=5)
    reference_backend = create_backend(full)
    reference, _, _ = fit(full, reference_backend)

    short = make_config(epochs=2)
    _, events, _ = fit(short, create_backend(short), tmp_path)
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert checkpoint.status == "completed"
    resumed_backend = create_backend(full)
    resumed, _, _ = fit(full, resumed_backend, tmp_path, sequencer=next_session(events),
                        resume_from=checkpoint)
    assert resumed.resume.changed_settings == ("training.epochs",)
    assert not resumed.resume.config_hash_matches
    assert_same_final_state(reference_backend, reference, resumed_backend, resumed)


def test_stop_inside_an_epoch_then_resume_equals_uninterrupted(tmp_path):
    config = make_config(epochs=4)
    reference_backend = create_backend(config)
    reference, _, _ = fit(config, reference_backend)

    stop, sink = stop_in_epoch(3, batch=4)
    first, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,))
    assert (first.status, first.interrupted_epoch, first.rolled_back) == ("interrupted", 3, True)
    assert events[-1].data == {"epoch": 2, "step": 12, "last_checkpoint_epoch": 2, "abort": False}
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert checkpoint.epochs_completed == 2  # the partial epoch 3 was never saved

    resumed_backend = create_backend(config)
    resumed, _, _ = fit(config, resumed_backend, tmp_path, sequencer=next_session(events),
                        resume_from=checkpoint)
    assert_same_final_state(reference_backend, reference, resumed_backend, resumed)


def test_two_consecutive_resumes(tmp_path):
    config = make_config(epochs=4)
    reference_backend = create_backend(config)
    reference, _, _ = fit(config, reference_backend)

    events = ()
    sequencer = None
    for k in (1, 3):
        stop, sink = stop_after_epoch(k)
        checkpoint = None if k == 1 else read_checkpoint(tmp_path / "checkpoints/latest.npz")
        _, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,),
                           sequencer=sequencer, resume_from=checkpoint)
        sequencer = next_session(events)
    final_backend = create_backend(config)
    final, final_events, _ = fit(config, final_backend, tmp_path, sequencer=sequencer,
                                 resume_from=read_checkpoint(tmp_path / "checkpoints/latest.npz"))
    assert final_events[0].session == 3
    assert_same_final_state(reference_backend, reference, final_backend, final)


def test_adam_t_m_v_are_restored_exactly(tmp_path):
    config = make_config(epochs=4)
    stop, sink = stop_after_epoch(2)
    _, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,))
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")

    backend = create_backend(config)
    immediate = StopToken()
    immediate.request()  # resume, then stop before the first batch: nothing trains
    result, _, _ = fit(config, backend, sequencer=next_session(events), resume_from=checkpoint,
                       stop=immediate)
    assert result.status == "interrupted" and result.epochs_completed == 2
    restored = backend.state_dict()
    assert restored.meta["optimizer"]["t"] == 12
    assert {n for n in restored.arrays if n.startswith("optimizer.")} == {
        f"optimizer.{s}.{p}" for s in "mv" for p in ("W1", "b1", "W2", "b2")}
    assert state_bytes(restored) == state_bytes(checkpoint.state)


def test_history_counters_baseline_and_selector_are_restored(tmp_path):
    config = make_config(epochs=4)
    stop, sink = stop_after_epoch(2)
    first, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,))
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    immediate = StopToken()
    immediate.request()
    resumed, resumed_events, trainer = fit(config, create_backend(config),
                                           sequencer=next_session(events),
                                           resume_from=checkpoint, stop=immediate)
    assert resumed.history == first.history
    assert resumed.baseline == first.baseline
    assert (resumed.steps, resumed.samples_seen) == (first.steps, first.samples_seen) == (12, 84)
    assert (resumed.best_epoch, resumed.best_value) == (first.best_epoch, first.best_value)
    assert trainer._selector.state_dict() == checkpoint.selector
    # No epoch-0 validation on resume: the baseline comes from the checkpoint.
    assert E.VALIDATION_COMPLETED not in [e.type for e in resumed_events]


def test_early_stopping_counts_continue_across_a_resume(tmp_path):
    """bad_rounds carried over: the resumed run stops at the same epoch as the uninterrupted one."""
    early = {"patience": 2}
    losses = [1.0, 0.9, 0.95, 0.97, 0.99]  # baseline, epochs 1..4: best at 1, stops at 3
    config = make_config(epochs=6, early_stopping=early)
    reference, _, _ = fit(config, ScriptedBackend(val_losses=losses))
    assert reference.status == "early_stopped" and reference.epochs_completed == 3

    stop, sink = stop_after_epoch(2)
    _, events, _ = fit(config, ScriptedBackend(val_losses=losses), tmp_path, stop=stop,
                       extra_sinks=(sink,))
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert checkpoint.selector["bad_rounds"] == 1
    # The scripted backend indexes its losses by validation round; skip the ones already used.
    resumed, _, _ = fit(config, ScriptedBackend(val_losses=losses[3:]), tmp_path,
                        sequencer=next_session(events), resume_from=checkpoint)
    assert resumed.status == "early_stopped" and resumed.epochs_completed == 3
    assert (resumed.best_epoch, resumed.best_value) == (reference.best_epoch, reference.best_value)
    assert read_checkpoint(tmp_path / "checkpoints/latest.npz").status == "early_stopped"


# --- restoration safety ---------------------------------------------------------------


@pytest.fixture
def stopped_run(tmp_path):
    """A 4-epoch Adam run stopped after epoch 2. Returns (config, checkpoint, events, dir)."""
    config = make_config(epochs=4)
    stop, sink = stop_after_epoch(2)
    _, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,))
    return config, read_checkpoint(tmp_path / "checkpoints/latest.npz"), events, tmp_path


def attempt(config, backend, checkpoint, events, *, summary=None, memory=None):
    """Try to resume with a fresh trainer; events go to `memory`."""
    dataset = make_dataset(config)
    summary = DatasetSummary.from_dataset(dataset) if summary is None else summary
    trainer = Trainer(config, backend, sequencer=next_session(events),
                      sinks=() if memory is None else (memory,), resume_from=checkpoint)
    trainer.fit(dataset.train, dataset.val, summary)


def test_mismatched_dataset_fingerprint_is_rejected_and_changes_nothing(stopped_run):
    config, checkpoint, events, _ = stopped_run
    backend = create_backend(config)
    before = state_bytes(backend.state_dict())
    dataset = make_dataset(config)
    forged = DatasetSummary("sha256:" + "0" * 64, len(dataset.train), len(dataset.val),
                            len(dataset.test))
    memory = MemorySink()
    with pytest.raises(ResumeMismatchError, match="dataset fingerprint differs"):
        attempt(config, backend, checkpoint, events, summary=forged, memory=memory)
    assert state_bytes(backend.state_dict()) == before
    assert memory.events == ()  # no session was opened


def test_data_from_another_data_seed_is_rejected(stopped_run):
    """A different data_seed also changes the trajectory hash; the fingerprint is checked too."""
    config, checkpoint, events, _ = stopped_run
    other = dataclasses.replace(config, data_seed=12)
    dataset = make_dataset(other)
    with pytest.raises(ResumeMismatchError, match="dataset fingerprint differs"):
        check_resume(checkpoint, config=config, run_id="test-run",
                     dataset_fingerprint=dataset.fingerprint,
                     dataset_sizes={"train": 42, "val": 9, "test": 9},
                     backend=create_backend(config))


@pytest.mark.parametrize("change", [
    lambda c: dataclasses.replace(c, optimizer=dataclasses.replace(c.optimizer, learning_rate=0.02)),
    lambda c: dataclasses.replace(c, seed=4),
    lambda c: dataclasses.replace(c, training=dataclasses.replace(c.training, batch_size=7)),
    lambda c: dataclasses.replace(c, training=dataclasses.replace(c.training, validate_every=2)),
    lambda c: dataclasses.replace(c, early_stopping=dataclasses.replace(c.early_stopping, patience=3)),
], ids=["learning_rate", "seed", "batch_size", "validate_every", "patience"])
def test_incompatible_trajectory_hash_is_rejected_and_changes_nothing(stopped_run, change):
    config, checkpoint, events, _ = stopped_run
    changed = change(config)
    backend = ScriptedBackend()
    memory = MemorySink()
    with pytest.raises(ResumeMismatchError, match="trajectory_hash differs"):
        attempt(changed, backend, checkpoint, events, memory=memory)
    assert "load_state_dict" not in backend.calls
    assert memory.events == ()


@pytest.mark.parametrize("change, setting", [
    (lambda c: dataclasses.replace(c, run_name="renamed"), "run_name"),
    (lambda c: dataclasses.replace(c, training=dataclasses.replace(c.training, log_every_n_batches=3)),
     "training.log_every_n_batches"),
    (lambda c: dataclasses.replace(c, checkpoint=dataclasses.replace(c.checkpoint, root_dir="elsewhere")),
     "checkpoint.root_dir"),
])
def test_settings_outside_the_trajectory_may_change_and_are_reported(stopped_run, change, setting):
    config, checkpoint, events, _ = stopped_run
    changed = change(config)
    result, _, _ = fit(changed, create_backend(changed), sequencer=next_session(events),
                       resume_from=checkpoint)
    assert result.resume.changed_settings == (setting,)
    assert not result.resume.config_hash_matches


def test_different_model_architecture_is_rejected_before_loading(stopped_run):
    config, checkpoint, events, _ = stopped_run
    backend = NumpyBackend(layer_sizes=(4, 8, 3), dtype="float64", optimizer=config.optimizer,
                           rng=RandomStreams.from_config(config).init())
    before = state_bytes(backend.state_dict())
    with pytest.raises(ResumeMismatchError, match="backend differs"):
        attempt(config, backend, checkpoint, events)
    assert state_bytes(backend.state_dict()) == before


def test_other_run_id_is_rejected(stopped_run):
    config, checkpoint, events, _ = stopped_run
    last = events[-1]
    foreign = Event(run_id="other-run", session=last.session, seq=last.seq, time=last.time,
                    elapsed_s=last.elapsed_s, type=last.type, data=last.data)
    trainer = Trainer(config, create_backend(config), resume_from=checkpoint,
                      sequencer=EventSequencer("other-run", previous=foreign))
    dataset = make_dataset(config)
    with pytest.raises(ResumeMismatchError, match="belongs to run 'test-run'"):
        trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))


def test_backend_rejecting_the_state_leaves_trainer_and_backend_unchanged(stopped_run):
    """The last line of defence: load_state_dict validates before copying in."""
    config, checkpoint, events, _ = stopped_run
    backend = create_backend(config)
    before = state_bytes(backend.state_dict())
    # Same architecture and description, but a negative second moment slipped through.
    arrays = dict(checkpoint.state.arrays)
    arrays["optimizer.v.b1"] = -np.ones_like(arrays["optimizer.v.b1"])
    from nnlab.training.backend import BackendState, BackendStateError
    bad = dataclasses.replace(checkpoint, state=BackendState(arrays=arrays, meta=checkpoint.state.meta))
    memory = MemorySink()
    with pytest.raises(BackendStateError, match="negative second moments"):
        attempt(config, backend, bad, events, memory=memory)
    assert state_bytes(backend.state_dict()) == before
    assert memory.events == ()


def test_restored_backend_shares_no_memory_with_the_checkpoint(stopped_run):
    config, checkpoint, events, _ = stopped_run
    backend = create_backend(config)
    original = state_bytes(checkpoint.state)
    fit(config, backend, sequencer=next_session(events), resume_from=checkpoint)
    params = backend._model.params
    moments = {**backend._optimizer.m, **backend._optimizer.v}
    for array in checkpoint.state.arrays.values():
        assert not any(np.shares_memory(array, live) for live in (*params.values(), *moments.values()))
    assert state_bytes(checkpoint.state) == original  # training on did not touch it


def test_resume_requires_a_later_session_and_a_checkpoint(stopped_run):
    config, checkpoint, events, _ = stopped_run
    with pytest.raises(TrainingError, match="session >= 2"):
        Trainer(config, create_backend(config), sequencer=make_sequencer(), resume_from=checkpoint)
    with pytest.raises(TrainingError, match="must resume from a checkpoint"):
        Trainer(config, create_backend(config), sequencer=next_session(events))
    with pytest.raises(TypeError):
        Trainer(config, create_backend(config), sequencer=next_session(events), resume_from="x.npz")


def test_completed_run_needs_more_epochs_and_early_stopped_run_is_final(tmp_path):
    config = make_config(epochs=2)
    _, events, _ = fit(config, create_backend(config), tmp_path)
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    with pytest.raises(ResumeMismatchError, match="raise training.epochs"):
        attempt(config, create_backend(config), checkpoint, events)

    early = make_config(epochs=6, early_stopping={"patience": 1})
    stopped_dir = tmp_path / "early"
    stopped_dir.mkdir()
    result, events, _ = fit(early, ScriptedBackend(val_losses=[1.0, 0.9, 0.95]), stopped_dir)
    assert result.status == "early_stopped"
    checkpoint = read_checkpoint(stopped_dir / "checkpoints/latest.npz")
    with pytest.raises(ResumeMismatchError, match="cannot be resumed"):
        attempt(early, ScriptedBackend(), checkpoint, events)


# --- environment differences -----------------------------------------------------------


def test_environment_differences_are_reported_and_warned(stopped_run, monkeypatch):
    config, checkpoint, events, _ = stopped_run
    changed = describe_environment()
    changed["numpy"] = "9.9.9"
    changed["blas"] = {"status": "build_configuration", "name": "openblas", "version": "0.3"}
    changed["thread_variables"]["OMP_NUM_THREADS"] = "1"
    monkeypatch.setattr(ckpt, "describe_environment", lambda: changed)
    with pytest.warns(EnvironmentChangedWarning, match="not expected to be bit-identical"):
        result, _, _ = fit(config, create_backend(config), sequencer=next_session(events),
                           resume_from=checkpoint)
    differences = result.resume.environment_differences
    assert any(d.startswith("numpy: ") and "'9.9.9'" in d for d in differences)
    assert any(d.startswith("blas.name: ") for d in differences)
    assert any(d.startswith("thread_variables.OMP_NUM_THREADS: ") for d in differences)
    assert not result.resume.bit_exact_basis


def test_same_environment_gives_no_warning(stopped_run):
    config, checkpoint, events, _ = stopped_run
    result, _, _ = fit(config, create_backend(config), sequencer=next_session(events),
                       resume_from=checkpoint)  # filterwarnings=error would fail on a warning
    assert result.resume.bit_exact_basis


# --- the trainer's checkpoint lifecycle --------------------------------------------------


def test_best_is_written_before_latest_and_only_when_improved(tmp_path):
    losses = [2.0, 1.0, 1.5, 0.5]  # baseline, then epochs 1..3: improve, worse, improve
    _, events, _ = fit(make_config(epochs=3), ScriptedBackend(val_losses=losses), tmp_path)
    saved = [(e.data["epoch"], e.data["kind"]) for e in events if e.type == E.CHECKPOINT_SAVED]
    assert saved == [(1, "best"), (1, "latest"), (2, "latest"), (3, "best"), (3, "latest")]
    kinds = [e.type for e in events]
    epoch_3 = kinds.index(E.EPOCH_COMPLETED, kinds.index(E.EPOCH_STARTED, len(kinds) - 15))
    assert kinds[epoch_3:epoch_3 + 4] == [E.EPOCH_COMPLETED, E.VALIDATION_COMPLETED,
                                          E.CHECKPOINT_SAVED, E.CHECKPOINT_SAVED]
    for event in events:
        if event.type == E.CHECKPOINT_SAVED:
            assert event.data["path"] == f"checkpoints/{event.data['kind']}.npz"
            assert event.data["bytes"] > 0


def test_best_checkpoint_holds_the_best_epoch(tmp_path):
    losses = [2.0, 1.0, 0.5, 1.5]  # best at epoch 2
    result, _, _ = fit(make_config(epochs=3), ScriptedBackend(val_losses=losses), tmp_path)
    best = read_checkpoint(tmp_path / "checkpoints/best.npz")
    latest = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert (best.kind, best.epochs_completed, best.selector["best_epoch"]) == ("best", 2, 2)
    assert latest.epochs_completed == 3 and result.best_epoch == 2


def test_ties_do_not_rewrite_best(tmp_path):
    losses = [2.0, 1.0, 1.0, 1.0]
    _, events, _ = fit(make_config(epochs=3), ScriptedBackend(val_losses=losses), tmp_path)
    assert [e.data["epoch"] for e in events
            if e.type == E.CHECKPOINT_SAVED and e.data["kind"] == "best"] == [1]


@pytest.mark.parametrize("settings, expected", [
    ({"save_best": False}, ["latest.npz"]),
    ({"save_latest": False}, ["best.npz"]),
    ({"enabled": False}, []),
])
def test_checkpoint_settings_select_what_is_written(tmp_path, settings, expected):
    config = make_config(epochs=2)
    config = dataclasses.replace(config, checkpoint=dataclasses.replace(config.checkpoint, **settings))
    fit(config, ScriptedBackend(), tmp_path)
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == expected


def test_without_a_writer_nothing_is_written_and_events_are_unchanged(tmp_path):
    result, events, _ = fit(make_config(epochs=2), ScriptedBackend())
    assert E.CHECKPOINT_SAVED not in [e.type for e in events]
    assert result.last_checkpoint_epoch is None
    assert list(tmp_path.iterdir()) == []


def test_validate_every_skips_best_on_unvalidated_epochs(tmp_path):
    config = make_config(epochs=3, validate_every=2)
    _, events, _ = fit(config, ScriptedBackend(val_losses=[2.0, 1.0, 0.5]), tmp_path)
    saved = [(e.data["epoch"], e.data["kind"]) for e in events if e.type == E.CHECKPOINT_SAVED]
    assert saved == [(1, "latest"), (2, "best"), (2, "latest"), (3, "best"), (3, "latest")]


def test_no_checkpoint_is_written_after_a_failed_update(tmp_path):
    from nnlab.training.trainer import TrainingFailed
    memory = MemorySink()
    with pytest.raises(TrainingFailed):
        fit(make_config(epochs=3), ScriptedBackend(fail_at_step=9), tmp_path, memory=memory)
    assert memory.events[-1].data["last_checkpoint_epoch"] == 1
    assert read_checkpoint(tmp_path / "checkpoints/latest.npz").epochs_completed == 1


def test_keyboard_interrupt_mid_epoch_writes_nothing_for_that_epoch(tmp_path):
    memory = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        fit(make_config(epochs=3), ScriptedBackend(interrupt_at_step=9), tmp_path, memory=memory)
    assert memory.events[-1].data == {"epoch": 2, "step": 8, "last_checkpoint_epoch": 1,
                                      "abort": True}
    assert read_checkpoint(tmp_path / "checkpoints/latest.npz").epochs_completed == 1


def test_copied_checkpoint_directory_resumes_identically(stopped_run, tmp_path_factory):
    """Checkpoints hold no absolute paths: a moved run directory still resumes."""
    config, _, events, directory = stopped_run
    moved = tmp_path_factory.mktemp("moved")
    shutil.copytree(directory / "checkpoints", moved / "checkpoints")
    a_backend, b_backend = create_backend(config), create_backend(config)
    a, _, _ = fit(config, a_backend, sequencer=next_session(events),
                  resume_from=read_checkpoint(directory / "checkpoints/latest.npz"))
    b, _, _ = fit(config, b_backend, sequencer=next_session(events),
                  resume_from=read_checkpoint(moved / "checkpoints/latest.npz"))
    assert_same_final_state(a_backend, a, b_backend, b)
