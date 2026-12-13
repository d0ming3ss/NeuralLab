"""Extending a run (raising training.epochs) and the validate_every schedule.

The last configured epoch is always validated. If a shorter run's last epoch was
off the validate_every schedule, a longer uninterrupted run would not have
validated it, so extending would not be equivalent: `check_resume` rejects it.
Extensions whose history matches the longer run's schedule are accepted and give
the uninterrupted result exactly.
"""

import dataclasses
import re

import pytest
from checkpoint_helpers import fit, state_bytes, without_durations
from trainer_fakes import StopAt, make_config

from nnlab.backends import create_backend
from nnlab.training.checkpoint import read_checkpoint
from nnlab.training.errors import ResumeMismatchError
from nnlab.training.events import EventSequencer, EventType
from nnlab.training.trainer import StopToken


def extend(tmp_path, short_epochs, long_epochs, validate_every):
    short = make_config(epochs=short_epochs, validate_every=validate_every)
    _, events, _ = fit(short, create_backend(short), tmp_path)
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    long = make_config(epochs=long_epochs, validate_every=validate_every)
    return long, checkpoint, EventSequencer("test-run", previous=events[-1])


@pytest.mark.parametrize("short, long, every", [(4, 6, 2), (3, 7, 3), (2, 5, 1)])
def test_compatible_extension_equals_the_uninterrupted_longer_run(tmp_path, short, long, every):
    config, checkpoint, sequencer = extend(tmp_path, short, long, every)
    backend = create_backend(config)
    resumed, _, _ = fit(config, backend, tmp_path, sequencer=sequencer, resume_from=checkpoint)
    reference_backend = create_backend(config)
    reference, _, _ = fit(config, reference_backend)
    assert state_bytes(backend.state_dict()) == state_bytes(reference_backend.state_dict())
    assert without_durations(resumed.history) == without_durations(reference.history)
    assert (resumed.best_epoch, resumed.best_value) == (reference.best_epoch, reference.best_value)


@pytest.mark.parametrize("short, long, every, off", [(3, 6, 2, [3]), (5, 9, 4, [5]), (2, 3, 3, [2])])
def test_extension_after_an_off_schedule_final_validation_is_rejected(tmp_path, short, long, every, off):
    config, checkpoint, sequencer = extend(tmp_path, short, long, every)
    assert checkpoint.history[-1]["val"] is not None  # validated only as the final epoch
    backend = create_backend(config)
    before = state_bytes(backend.state_dict())
    with pytest.raises(ResumeMismatchError, match=re.escape(f"epoch(s) {off} were validated only because")):
        fit(config, backend, tmp_path, sequencer=sequencer, resume_from=checkpoint)
    assert state_bytes(backend.state_dict()) == before
    assert read_checkpoint(tmp_path / "checkpoints/latest.npz").epochs_completed == short


def test_the_rejection_explains_what_to_do(tmp_path):
    config, checkpoint, sequencer = extend(tmp_path, 3, 6, 2)
    with pytest.raises(ResumeMismatchError, match="Start a new run with the larger epoch count"):
        fit(config, create_backend(config), tmp_path, sequencer=sequencer, resume_from=checkpoint)


def test_ordinary_resume_with_validate_every_is_unchanged(tmp_path):
    """A stop after an unvalidated epoch (3 of 6, validate_every 2) resumes as before."""
    config = make_config(epochs=6, validate_every=2)
    stop = StopToken()
    sink = StopAt(stop, lambda e: e.type == EventType.EPOCH_COMPLETED and e.data["epoch"] == 3)
    _, events, _ = fit(config, create_backend(config), tmp_path, stop=stop, extra_sinks=(sink,))
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert checkpoint.epochs_completed == 3 and checkpoint.history[-1]["val"] is None
    backend = create_backend(config)
    resumed, _, _ = fit(config, backend, tmp_path, resume_from=checkpoint,
                        sequencer=EventSequencer("test-run", previous=events[-1]))
    reference_backend = create_backend(config)
    reference, _, _ = fit(config, reference_backend)
    assert state_bytes(backend.state_dict()) == state_bytes(reference_backend.state_dict())
    assert without_durations(resumed.history) == without_durations(reference.history)


def test_changing_validate_every_is_still_a_trajectory_mismatch(tmp_path):
    config, checkpoint, sequencer = extend(tmp_path, 4, 6, 2)
    other = dataclasses.replace(config, training=dataclasses.replace(config.training, validate_every=1))
    with pytest.raises(ResumeMismatchError, match="trajectory_hash differs"):
        fit(other, create_backend(other), tmp_path, sequencer=sequencer, resume_from=checkpoint)
