"""The Trainer: lifecycle, metrics, validation isolation, selection, interruption, failures.

Data: 60 synthetic samples -> train 42, val 9, test 9. batch_size 8 gives 6
batches (5 x 8 + 2); eval_batch_size 4 gives validation batches of 4, 4, 1.
"""

import ast
import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest
from trainer_fakes import (
    FailingSink,
    ScriptedBackend,
    StopAt,
    counting_clock,
    make_config,
    make_dataset,
    make_sequencer,
    run,
)

from nnlab.backends import create_backend
from nnlab.training.errors import NonFiniteError, TrainingError
from nnlab.training.events import EventIOError, EventSequencer, EventType, MemorySink, check_order
from nnlab.training.trainer import DatasetSummary, StopToken, Trainer, TrainingFailed

E = EventType
TRAINER_SOURCE = Path(__file__).resolve().parents[2] / "src/nnlab/training/trainer.py"


def types(events):
    return [e.type for e in events]


def of_type(events, kind):
    return [e.data for e in events if e.type == kind]


def assert_valid_session(events):
    """seq order, a run_started opener, exactly one terminal event, and it is last."""
    previous = None
    for event in events:
        check_order(previous, event)
        previous = event
    terminals = [e for e in events if e.type in (E.TRAINING_COMPLETED, E.TRAINING_INTERRUPTED,
                                                  E.TRAINING_FAILED)]
    assert len(terminals) == 1 and events[-1] is terminals[0]


def same_state(a, b):
    return set(a.arrays) == set(b.arrays) and all(
        a.arrays[k].dtype == b.arrays[k].dtype and a.arrays[k].tobytes() == b.arrays[k].tobytes()
        for k in a.arrays) and dict(a.meta) == dict(b.meta)


# --- 1. backend-agnostic ---------------------------------------------------


def test_trainer_runs_any_protocol_backend():
    result, events = run(make_config(), ScriptedBackend())
    assert result.status == "completed" and result.epochs_completed == 3
    assert_valid_session(events)


def test_trainer_module_imports_no_backend_model_or_optimizer():
    tree = ast.parse(TRAINER_SOURCE.read_text())
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m.startswith(("nnlab.backends", "nnlab.numpy_nn")) for m in modules)
    assert "Numpy" not in TRAINER_SOURCE.read_text()


def test_non_backend_objects_are_rejected():
    with pytest.raises(TypeError):
        Trainer(make_config(), object(), sequencer=make_sequencer())


def test_trainer_also_drives_the_numpy_backend():
    config = make_config()
    result, events = run(config, create_backend(config))
    assert result.status == "completed"
    assert result.history[-1].train.loss < result.history[0].train.loss
    assert_valid_session(events)


# --- 2-4. counts and metrics -----------------------------------------------


def test_lifecycle_event_order():
    _, events = run(make_config(epochs=2), ScriptedBackend())
    epoch = [E.EPOCH_STARTED] + [E.BATCH_COMPLETED] * 6 + [E.EPOCH_COMPLETED, E.VALIDATION_COMPLETED]
    assert types(events) == [E.RUN_STARTED, E.VALIDATION_COMPLETED, *epoch, *epoch,
                             E.TRAINING_COMPLETED]


@pytest.mark.parametrize("drop_last, batches, samples", [(False, 6, 42), (True, 5, 40)])
def test_batch_and_epoch_counts(drop_last, batches, samples):
    backend = ScriptedBackend()
    result, events = run(make_config(drop_last=drop_last), backend)
    assert backend.calls.count("train_step") == 3 * batches == result.steps
    assert result.samples_seen == 3 * samples
    assert [d["num_batches"] for d in of_type(events, E.EPOCH_STARTED)] == [batches] * 3
    for record in result.history:
        assert (record.train.batches, record.train.samples) == (batches, samples)
    steps = [d["step"] for d in of_type(events, E.BATCH_COMPLETED)]
    assert steps == list(range(1, 3 * batches + 1))
    assert [d["epoch"] for d in of_type(events, E.EPOCH_COMPLETED)] == [1, 2, 3]


def test_batch_events_follow_log_every_and_always_include_the_last_batch():
    _, events = run(make_config(epochs=1, log_every_n_batches=4), ScriptedBackend())
    assert [(d["batch"], d["samples_seen"]) for d in of_type(events, E.BATCH_COMPLETED)] == [
        (4, 32), (6, 42)]


def test_training_metrics_are_sample_weighted_running_averages():
    losses = [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]  # the last batch has only 2 samples
    result, events = run(make_config(epochs=1), ScriptedBackend(train_losses=losses))
    expected = (sum(l * 8 for l in losses[:5]) + losses[5] * 2) / 42
    train = result.history[0].train
    assert train.loss == pytest.approx(expected, abs=1e-15)
    assert train.loss != pytest.approx(sum(losses) / 6)  # not an unweighted batch mean
    assert of_type(events, E.EPOCH_COMPLETED)[0]["loss"] == train.loss
    assert train.accuracy == train.correct / 42


def test_epoch_training_metrics_need_no_extra_pass():
    backend = ScriptedBackend()
    run(make_config(epochs=2, validate_before_training=False), backend)
    assert backend.calls.count("train_step") == 12
    assert backend.calls.count("eval_mode") == 2  # one validation per epoch, nothing else


def test_validation_metrics_are_sample_weighted_over_uneven_batches():
    backend = ScriptedBackend(val_losses=[2.0, 1.5], val_correct=[1, 3])
    result, events = run(make_config(epochs=1), backend)
    val = result.history[0].val
    # Batches 4, 4, 1, each with correct = min(size, 3): 3 + 3 + 1.
    assert (val.loss, val.samples, val.correct, val.split) == (1.5, 9, 7, "val")
    assert val.accuracy == 7 / 9
    assert backend.calls.count("eval_batch") == 2 * 3


# --- 5. the test split -----------------------------------------------------


def test_fit_never_sees_the_test_split():
    config = make_config(epochs=2)
    dataset = make_dataset(config)
    backend = ScriptedBackend()
    run(config, backend)
    rows = lambda split: {r.tobytes() for r in split.X}  # noqa: E731
    assert rows(dataset.train) | rows(dataset.val) == backend.seen_rows
    assert not rows(dataset.test) & backend.seen_rows


def test_fit_accepts_only_train_and_val_splits():
    assert list(inspect.signature(Trainer.fit).parameters) == ["self", "train", "val", "dataset"]
    config = make_config()
    dataset = make_dataset(config)
    trainer = Trainer(config, ScriptedBackend(), sequencer=make_sequencer())
    with pytest.raises(TypeError):
        trainer.fit(dataset, dataset.val, DatasetSummary.from_dataset(dataset))
    summary = DatasetSummary.from_dataset(dataset)
    assert {f.name for f in dataclasses.fields(summary)} == {"fingerprint", "train", "val", "test"}


# --- 6. validation isolation -----------------------------------------------


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_validation_does_not_change_the_training_trajectory(optimizer):
    with_val = make_config(epochs=4, optimizer=optimizer)
    # Validated only after the last epoch, and no baseline.
    without = make_config(epochs=4, optimizer=optimizer, validate_every=4,
                          validate_before_training=False)
    a, b = create_backend(with_val), create_backend(without)
    ra, _ = run(with_val, a)
    rb, _ = run(without, b)
    assert sum(r.val is not None for r in ra.history) == 4
    assert sum(r.val is not None for r in rb.history) == 1
    assert same_state(a.state_dict(), b.state_dict())
    # Durations differ (validation reads the clock); the numbers do not.
    key = lambda r: (r.train.loss, r.train.correct, r.train.samples)  # noqa: E731
    assert [key(r) for r in ra.history] == [key(r) for r in rb.history]


def test_validation_never_calls_train_step():
    backend = ScriptedBackend()
    run(make_config(epochs=2), backend)
    calls = backend.calls
    for start in [i for i, c in enumerate(calls) if c == "eval_mode"]:
        assert calls[start + 1:start + 4] == ["eval_batch"] * 3


# --- 7. epoch-0 baseline ---------------------------------------------------


def test_baseline_is_epoch_zero_and_informational():
    backend = ScriptedBackend(val_losses=[0.01, 5.0, 6.0])  # baseline beats every epoch
    result, events = run(make_config(epochs=2), backend)
    baseline = of_type(events, E.VALIDATION_COMPLETED)[0]
    assert events[1].type == E.VALIDATION_COMPLETED and baseline["epoch"] == 0
    assert baseline["improved"] is False and baseline["best_epoch"] is None
    assert result.baseline.epoch == 0 and result.baseline.loss == 0.01
    assert result.best_epoch == 1 and result.best_value == 5.0  # baseline never selected


def test_baseline_can_be_disabled():
    result, events = run(make_config(validate_before_training=False), ScriptedBackend())
    assert result.baseline is None
    assert events[1].type == E.EPOCH_STARTED


# --- 8-10. model selection and early stopping -------------------------------


def test_early_stopping_is_disabled_by_default():
    backend = ScriptedBackend(val_losses=[9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result, events = run(make_config(epochs=6), backend)
    assert result.status == "completed" and result.epochs_completed == 6
    assert result.best_epoch == 1
    assert E.EARLY_STOPPING_TRIGGERED not in types(events)
    assert of_type(events, E.TRAINING_COMPLETED)[0]["status"] == "completed"


def test_best_epoch_tracking_keeps_the_earliest_tie():
    backend = ScriptedBackend(val_losses=[9.0, 1.0, 0.5, 0.5, 0.7])
    result, events = run(make_config(epochs=4), backend)
    assert result.best_epoch == 2 and result.best_value == 0.5
    assert [r.improved for r in result.history] == [True, True, False, False]
    assert [r.best_epoch for r in result.history] == [1, 2, 2, 2]
    assert [d["bad_rounds"] for d in of_type(events, E.VALIDATION_COMPLETED)] == [0, 0, 0, 1, 2]


def test_patience_stops_at_the_expected_epoch():
    backend = ScriptedBackend(val_losses=[9.0, 1.0, 0.9, 0.95, 0.91, 0.5])
    config = make_config(epochs=10, early_stopping={"patience": 2, "min_delta": 0.05})
    result, events = run(config, backend)
    # 1.0 best; 0.9 improves by 0.1; 0.95 and 0.91 do not beat 0.9 - 0.05 -> stop after epoch 4.
    assert result.status == "early_stopped" and result.epochs_completed == 4
    assert result.best_epoch == 2
    assert types(events)[-2:] == [E.EARLY_STOPPING_TRIGGERED, E.TRAINING_COMPLETED]
    triggered = of_type(events, E.EARLY_STOPPING_TRIGGERED)[0]
    assert triggered == {"epoch": 4, "best_epoch": 2, "best_value": result.best_value,
                         "patience": 2}
    assert result.best_value == pytest.approx(0.9, abs=1e-15)  # (0.9*4 + 0.9*4 + 0.9) / 9
    assert of_type(events, E.TRAINING_COMPLETED)[0]["status"] == "early_stopped"
    assert_valid_session(events)


def test_patience_counts_validation_rounds_with_validate_every():
    backend = ScriptedBackend(val_losses=[9.0, 1.0, 2.0, 3.0])
    config = make_config(epochs=10, validate_every=2, early_stopping={"patience": 2})
    result, _ = run(config, backend)
    assert result.epochs_completed == 6  # rounds at epochs 2, 4, 6
    assert [r.val is not None for r in result.history] == [False, True] * 3
    assert result.best_epoch == 2


def test_last_epoch_is_always_validated():
    result, _ = run(make_config(epochs=3, validate_every=2), ScriptedBackend())
    assert [r.val is not None for r in result.history] == [False, True, True]


def test_val_accuracy_monitor_uses_max_mode():
    backend = ScriptedBackend(val_correct=[0, 1, 3, 2])
    result, _ = run(make_config(epochs=3, early_stopping={"monitor": "val_accuracy"}), backend)
    assert result.best_epoch == 2 and result.best_value == 7 / 9


# --- 11-16. interruption and rollback ----------------------------------------


def stop_after_batch(stop, epoch, batch):
    return StopAt(stop, lambda e: e.type == E.BATCH_COMPLETED
                  and e.data["epoch"] == epoch and e.data["batch"] == batch)


def test_stop_between_batches_discards_the_epoch_and_rolls_back():
    stop, backend = StopToken(), ScriptedBackend()
    result, events = run(make_config(epochs=3), backend, stop=stop,
                         extra_sinks=[stop_after_batch(stop, 2, 3)])
    assert result.status == "interrupted"
    assert (result.interrupted_epoch, result.rolled_back) == (2, True)
    assert result.epochs_completed == 1 and len(result.history) == 1
    assert (result.steps, result.samples_seen) == (6, 42)  # back at the end of epoch 1
    assert [d["epoch"] for d in of_type(events, E.EPOCH_COMPLETED)] == [1]  # no partial epoch
    assert of_type(events, E.TRAINING_INTERRUPTED) == [
        {"epoch": 1, "step": 6, "last_checkpoint_epoch": None, "abort": False}]
    assert_valid_session(events)
    # Exactly 3 batches of epoch 2 ran; then load, then a verifying state_dict.
    assert backend.calls.count("train_step") == 9
    assert backend.calls[-2:] == ["load_state_dict", "state_dict"]


def test_rollback_restores_the_epoch_start_state_bit_for_bit():
    stop, backend = StopToken(), ScriptedBackend()
    run(make_config(epochs=3), backend, stop=stop, extra_sinks=[stop_after_batch(stop, 2, 3)])
    epoch_2_start = backend.snapshots[1]
    assert epoch_2_start.meta["t"] == 6
    assert same_state(backend.state_dict(), epoch_2_start)


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_numpy_rollback_equals_the_state_after_the_last_complete_epoch(optimizer):
    config = make_config(epochs=3, optimizer=optimizer)
    stop, interrupted = StopToken(), create_backend(config)
    result, _ = run(config, interrupted, stop=stop, extra_sinks=[stop_after_batch(stop, 2, 4)])
    assert result.rolled_back
    reference = create_backend(config)
    run(make_config(epochs=1, optimizer=optimizer), reference)
    a, b = interrupted.state_dict(), reference.state_dict()
    if optimizer == "adam":
        assert a.meta["optimizer"]["t"] == 6 and "optimizer.m.W1" in a.arrays
    assert same_state(a, b)


def test_snapshot_is_taken_before_the_first_batch_of_every_epoch():
    backend = ScriptedBackend()
    run(make_config(epochs=3), backend)
    calls = backend.calls
    starts = [i for i, c in enumerate(calls)
              if c == "train_step" and (i == 0 or calls[i - 1] != "train_step")]
    assert len(starts) == 3
    for i in starts:
        assert calls[i - 1] == "state_dict"
    # Each snapshot equals the state at the end of the previous epoch.
    assert [s.meta["t"] for s in backend.snapshots] == [0, 6, 12]


def test_stop_before_the_first_batch_is_a_no_op_rollback():
    stop, backend = StopToken(), ScriptedBackend()
    stop.request()
    result, events = run(make_config(), backend, stop=stop)
    assert result.status == "interrupted" and result.epochs_completed == 0
    assert backend.calls.count("train_step") == 0
    assert of_type(events, E.TRAINING_INTERRUPTED)[0]["epoch"] == 0
    assert_valid_session(events)


def test_stop_after_a_complete_epoch_keeps_it_and_does_not_roll_back():
    stop, backend = StopToken(), ScriptedBackend()
    sink = StopAt(stop, lambda e: e.type == E.EPOCH_COMPLETED and e.data["epoch"] == 1)
    result, events = run(make_config(epochs=3), backend, stop=stop, extra_sinks=[sink])
    assert result.status == "interrupted" and not result.rolled_back
    assert result.interrupted_epoch is None and result.epochs_completed == 1
    assert result.history[0].val is not None  # epoch 1 was validated before stopping
    assert "load_state_dict" not in backend.calls
    assert of_type(events, E.TRAINING_INTERRUPTED)[0]["epoch"] == 1


def test_stop_during_the_last_epoch_end_still_completes():
    stop = StopToken()
    sink = StopAt(stop, lambda e: e.type == E.EPOCH_COMPLETED and e.data["epoch"] == 3)
    result, _ = run(make_config(epochs=3), ScriptedBackend(), stop=stop, extra_sinks=[sink])
    assert result.status == "completed"


def test_failed_update_is_not_rolled_back_and_the_blocked_backend_is_not_queried():
    backend = ScriptedBackend(fail_at_step=9)
    memory = MemorySink()
    with pytest.raises(TrainingFailed) as caught:
        run(make_config(epochs=3), backend, memory=memory)
    failure = caught.value
    assert isinstance(failure.__cause__, NonFiniteError)
    assert (failure.phase, failure.epoch, failure.step) == ("train", 2, 8)
    # The last call is the failed step: no snapshot request, no load.
    assert backend.calls[-1] == "train_step"
    assert backend.calls.count("state_dict") == 2 and "load_state_dict" not in backend.calls
    failed = of_type(memory.events, E.TRAINING_FAILED)
    assert failed == [{"error_type": "NonFiniteError", "message": "non-finite parameter: model.w",
                       "phase": "train", "quantity": None, "names": [], "epoch": 2, "step": 8,
                       "last_checkpoint_epoch": None}]
    assert [d["epoch"] for d in of_type(memory.events, E.EPOCH_COMPLETED)] == [1]
    assert_valid_session(memory.events)


def test_keyboard_interrupt_mid_step_is_an_abort_not_a_rollback():
    backend = ScriptedBackend(interrupt_at_step=9)
    memory = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        run(make_config(epochs=3), backend, memory=memory)
    assert backend.calls[-1] == "train_step"
    assert "load_state_dict" not in backend.calls
    assert of_type(memory.events, E.TRAINING_INTERRUPTED) == [
        {"epoch": 2, "step": 8, "last_checkpoint_epoch": None, "abort": True}]
    assert_valid_session(memory.events)


def test_rollback_that_cannot_be_verified_fails_the_run():
    stop, backend = StopToken(), ScriptedBackend(corrupt_on_load=True)
    memory = MemorySink()
    with pytest.raises(TrainingFailed, match="could not be verified"):
        run(make_config(), backend, stop=stop, memory=memory,
            extra_sinks=[stop_after_batch(stop, 2, 2)])
    assert types(memory.events)[-1] == E.TRAINING_FAILED
    assert E.TRAINING_INTERRUPTED not in types(memory.events)  # no false rollback claim


# --- 17-19. events and failures -------------------------------------------


def test_sink_failure_stops_all_event_recording():
    failing = FailingSink(lambda e: e.type == E.EPOCH_COMPLETED)
    memory = MemorySink()
    with pytest.raises(TrainingFailed) as caught:
        run(make_config(), ScriptedBackend(), memory=memory, extra_sinks=[failing])
    assert isinstance(caught.value.__cause__, EventIOError)
    # The memory sink got the event the failing sink rejected, and nothing after it.
    assert types(memory.events)[-1] == E.EPOCH_COMPLETED
    assert E.TRAINING_FAILED not in types(memory.events)


def test_terminal_event_failure_keeps_the_original_error():
    failing = FailingSink(lambda e: e.type == E.TRAINING_FAILED)
    with pytest.raises(TrainingFailed) as caught:
        run(make_config(), ScriptedBackend(fail_at_step=3), extra_sinks=[failing])
    assert isinstance(caught.value.__cause__, NonFiniteError)
    assert any("recording the training_failed event also failed" in n
               for n in caught.value.__notes__)


def test_failure_before_run_started_propagates_unchanged():
    failing = FailingSink(lambda e: e.type == E.RUN_STARTED)
    memory = MemorySink()
    with pytest.raises(EventIOError):
        run(make_config(), ScriptedBackend(), memory=memory, extra_sinks=[failing])
    assert types(memory.events) == [E.RUN_STARTED]  # no orphaned terminal event


def test_validation_failure_reports_the_validate_phase():
    memory = MemorySink()
    with pytest.raises(TrainingFailed) as caught:
        run(make_config(), ScriptedBackend(eval_failure=2), memory=memory)
    assert caught.value.phase == "validate" and caught.value.epoch == 2
    assert of_type(memory.events, E.TRAINING_FAILED)[0]["phase"] == "validate"
    assert_valid_session(memory.events)


@pytest.mark.parametrize("backend", [
    ScriptedBackend(bad_result_at_step=2),
    ScriptedBackend(train_losses=[0.5, float("nan")]),
])
def test_invalid_or_non_finite_backend_results_fail_fast(backend):
    memory = MemorySink()
    with pytest.raises(TrainingFailed):
        run(make_config(), backend, memory=memory)
    assert backend.calls.count("train_step") == 2  # nothing was skipped past
    assert types(memory.events)[-1] == E.TRAINING_FAILED


def test_payloads_hold_no_user_paths():
    config = dataclasses.replace(make_config(), checkpoint=dataclasses.replace(
        make_config().checkpoint, root_dir="/Users/somebody/runs"))
    _, events = run(config, ScriptedBackend())
    assert events[0].data["config"]["checkpoint"]["root_dir"] == "<path>"
    assert "somebody" not in "".join(e.to_json() for e in events)


def test_fit_runs_once_and_resume_is_not_supported_yet():
    config = make_config()
    dataset = make_dataset(config)
    summary = DatasetSummary.from_dataset(dataset)
    trainer = Trainer(config, ScriptedBackend(), sequencer=make_sequencer())
    trainer.fit(dataset.train, dataset.val, summary)
    with pytest.raises(TrainingError):
        trainer.fit(dataset.train, dataset.val, summary)
    previous = MemorySink()
    run(config, ScriptedBackend(), memory=previous)
    resumed = EventSequencer("test-run", previous=previous.events[-1])
    with pytest.raises(TrainingError):
        Trainer(config, ScriptedBackend(), sequencer=resumed)


# --- 20. determinism ----------------------------------------------------------


def test_equivalent_runs_give_identical_events_and_state():
    config = make_config(epochs=3)
    a, b = create_backend(config), create_backend(config)
    _, ea = run(config, a)
    _, eb = run(config, b)
    assert [e.to_json() for e in ea] == [e.to_json() for e in eb]  # clocks are injected
    assert same_state(a.state_dict(), b.state_dict())


def test_a_different_seed_gives_a_different_run():
    a, b = create_backend(make_config(seed=1)), create_backend(make_config(seed=2))
    _, ea = run(make_config(seed=1), a)
    _, eb = run(make_config(seed=2), b)
    assert of_type(ea, E.EPOCH_COMPLETED) != of_type(eb, E.EPOCH_COMPLETED)
    assert not np.array_equal(a.state_dict().arrays["model.W1"], b.state_dict().arrays["model.W1"])


def test_durations_use_the_injected_clock():
    config = make_config(epochs=1, validate_before_training=False)
    dataset = make_dataset(config)
    trainer = Trainer(config, ScriptedBackend(), sequencer=make_sequencer(),
                      clock=counting_clock(2.0))
    result = trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
    assert result.history[0].train.duration_s == 2.0  # start and end of the epoch
    assert result.history[0].val.duration_s == 2.0
    # Clock reads: fit start 0, epoch 2 -> 4, validation 6 -> 8, end 10.
    assert result.total_duration_s == 10.0
