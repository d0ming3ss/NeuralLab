"""Atomic checkpoint publication: every failure before os.replace leaves the previous file intact.

Failures are injected at each step of `atomic_write` (write, sync, read-back,
verification, replace, directory sync), as OSError and as KeyboardInterrupt,
and once by killing a real process in the middle of a write.
"""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest
from checkpoint_helpers import fit
from trainer_fakes import make_config

import nnlab.training.checkpoint as ckpt
from nnlab.backends import create_backend
from nnlab.training.checkpoint import (
    CheckpointWriter,
    atomic_write,
    read_checkpoint,
    stale_temporaries,
)
from nnlab.training.errors import CheckpointError
from nnlab.training.events import EventType
from nnlab.training.trainer import TrainingFailed

SRC = Path(__file__).resolve().parents[2] / "src"


def listing(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


@pytest.fixture
def target(tmp_path):
    """A destination that already holds a previous version."""
    path = tmp_path / "latest.npz"
    path.write_bytes(b"previous version")
    return path


# --- success --------------------------------------------------------------------


def test_new_file_is_published_and_synced(tmp_path):
    path = tmp_path / "latest.npz"
    report = atomic_write(path, b"payload")
    assert path.read_bytes() == b"payload"
    assert listing(tmp_path) == ["latest.npz"]
    assert report.bytes == 7
    expected = "F_FULLFSYNC" if sys.platform == "darwin" else "fsync"
    assert report.file_sync == expected and report.directory_sync == expected


def test_existing_file_is_replaced(target):
    atomic_write(target, b"new version")
    assert target.read_bytes() == b"new version"
    assert listing(target.parent) == ["latest.npz"]


def test_temporary_names_are_unpredictable_and_exclusive(target, monkeypatch):
    names = []

    def capture(source, destination):
        names.append(source.name)
        raise OSError(errno.EIO, "stop here")

    monkeypatch.setattr(ckpt, "_replace", capture)
    # A file squatting on a pid-based name does not matter: mkstemp picks random names.
    (target.parent / f".latest.npz.tmp-{os.getpid()}").write_bytes(b"squatter")
    for _ in range(3):
        with pytest.raises(CheckpointError):
            atomic_write(target, b"x")
    assert len(set(names)) == 3
    assert all(n.startswith(".latest.npz.tmp-") and len(n) > len(".latest.npz.tmp-") + 6
               for n in names)
    assert str(os.getpid()) not in "".join(n.removeprefix(".latest.npz.tmp-") for n in names)


def test_missing_directory_is_an_error(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        atomic_write(tmp_path / "nowhere" / "latest.npz", b"x")


# --- failures before publication ------------------------------------------------------


def failing(error):
    def fail(*args, **kwargs):
        raise error
    return fail


def partial_write(fd, data):
    os.write(fd, data[: len(data) // 2])
    raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("hook, replacement, expected", [
    ("_write_all", partial_write, CheckpointError),
    ("_write_all", failing(KeyboardInterrupt()), KeyboardInterrupt),
    ("_sync_fd", failing(OSError(errno.EIO, "Input/output error")), CheckpointError),
    ("_sync_fd", failing(KeyboardInterrupt()), KeyboardInterrupt),
    ("_replace", failing(OSError(errno.EXDEV, "Cross-device link")), CheckpointError),
    ("_replace", failing(KeyboardInterrupt()), KeyboardInterrupt),
], ids=["write-ENOSPC", "write-interrupt", "fsync-EIO", "fsync-interrupt",
        "replace-EXDEV", "replace-interrupt"])
def test_failure_before_publication_keeps_the_previous_file(
        target, monkeypatch, hook, replacement, expected):
    """OSError becomes CheckpointError; interrupts propagate unchanged. Either way: no trace."""
    monkeypatch.setattr(ckpt, hook, replacement)
    with pytest.raises(expected) as caught:
        atomic_write(target, b"new version that must not appear")
    if expected is CheckpointError:
        assert "before publishing" in str(caught.value)
    assert target.read_bytes() == b"previous version"
    assert listing(target.parent) == ["latest.npz"]  # the temporary file is gone


def test_failed_verification_keeps_the_previous_file(target):
    seen = []

    def verify(temporary):
        seen.append(temporary.read_bytes())
        raise CheckpointError("verification failed")

    with pytest.raises(CheckpointError, match="verification failed"):
        atomic_write(target, b"new", verify=verify)
    assert seen == [b"new"]  # verification ran on the complete temporary file
    assert target.read_bytes() == b"previous version"
    assert listing(target.parent) == ["latest.npz"]


def test_read_back_mismatch_keeps_the_previous_file(target, monkeypatch):
    def short_write(fd, data):
        os.write(fd, data[:-1])  # reports success but drops a byte

    monkeypatch.setattr(ckpt, "_write_all", short_write)
    with pytest.raises(CheckpointError, match="does not read back"):
        atomic_write(target, b"new version")
    assert target.read_bytes() == b"previous version"
    assert listing(target.parent) == ["latest.npz"]


def test_failure_immediately_before_replace_keeps_the_previous_file(target, monkeypatch):
    """Everything up to and including verification succeeded; only the rename is missing."""
    events = []
    real_replace = ckpt._replace

    def verify(temporary):
        events.append("verified")

    def replace(source, destination):
        events.append("replace")
        assert source.read_bytes() == b"new"  # verified and complete, just not published
        raise OSError(errno.EIO, "power cut")

    monkeypatch.setattr(ckpt, "_replace", replace)
    with pytest.raises(CheckpointError):
        atomic_write(target, b"new", verify=verify)
    assert events == ["verified", "replace"]
    assert target.read_bytes() == b"previous version"
    assert listing(target.parent) == ["latest.npz"]
    monkeypatch.setattr(ckpt, "_replace", real_replace)
    atomic_write(target, b"new", verify=verify)  # and the next attempt succeeds
    assert target.read_bytes() == b"new"


def test_cleanup_failure_is_reported_not_hidden(target, monkeypatch):
    monkeypatch.setattr(ckpt, "_replace", failing(OSError(errno.EIO, "boom")))
    monkeypatch.setattr(ckpt.os, "unlink", failing(OSError(errno.EACCES, "denied")))
    with pytest.raises(CheckpointError) as caught:
        atomic_write(target, b"new")
    assert any("could not be removed" in note for note in caught.value.__notes__)
    assert target.read_bytes() == b"previous version"


# --- synchronisation fallbacks and failures after publication ----------------------------


@pytest.mark.skipif(not hasattr(ckpt.fcntl, "F_FULLFSYNC"), reason="macOS only")
def test_full_fsync_falls_back_to_fsync_when_refused(tmp_path, monkeypatch):
    real = ckpt.fcntl.fcntl

    def refuse(fd, command, *args):
        if command == ckpt.fcntl.F_FULLFSYNC:
            raise OSError(errno.ENOTSUP, "Operation not supported")
        return real(fd, command, *args)

    monkeypatch.setattr(ckpt.fcntl, "fcntl", refuse)
    report = atomic_write(tmp_path / "latest.npz", b"payload")
    assert (report.file_sync, report.directory_sync) == ("fsync", "fsync")


def test_unsupported_directory_sync_is_reported(tmp_path, monkeypatch):
    real = ckpt._sync_fd
    calls = []

    def sync(fd):
        calls.append(fd)
        if len(calls) == 2:  # the directory
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(fd)

    monkeypatch.setattr(ckpt, "_sync_fd", sync)
    report = atomic_write(tmp_path / "latest.npz", b"payload")
    assert report.directory_sync is None and not report.directory_synced
    assert (tmp_path / "latest.npz").read_bytes() == b"payload"


def test_directory_sync_error_after_publication_is_raised(target, monkeypatch):
    """The new, verified file is already in place; the error says so."""
    monkeypatch.setattr(ckpt, "_sync_directory", failing(OSError(errno.EIO, "I/O error")))
    with pytest.raises(CheckpointError, match="after publishing"):
        atomic_write(target, b"new")
    assert target.read_bytes() == b"new"
    assert listing(target.parent) == ["latest.npz"]


# --- a real crash ----------------------------------------------------------------------


CRASH_SCRIPT = """
import os, sys
import nnlab.training.checkpoint as ckpt
from pathlib import Path

def crash(fd):
    os._exit(42)  # killed after the data was written, before sync and rename

ckpt._sync_fd = crash
ckpt.atomic_write(Path(sys.argv[1]), b"half-finished new version")
"""


def test_process_killed_mid_write_leaves_previous_file_and_a_reported_temporary(target):
    result = subprocess.run(
        [sys.executable, "-c", CRASH_SCRIPT, str(target)], timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}, capture_output=True,
    )
    assert result.returncode == 42
    assert target.read_bytes() == b"previous version"
    stale = stale_temporaries(target.parent)
    assert len(stale) == 1 and stale[0].startswith(".latest.npz.tmp-")
    assert (target.parent / stale[0]).read_bytes() == b"half-finished new version"
    # Reported, never deleted automatically; the next write is unaffected.
    atomic_write(target, b"next version")
    assert target.read_bytes() == b"next version"
    assert stale_temporaries(target.parent) == stale


# --- through the writer and the trainer -----------------------------------------------


def test_failed_checkpoint_write_fails_the_run_and_keeps_the_previous_epoch(tmp_path, monkeypatch):
    config = make_config(epochs=3)
    real = ckpt._replace
    count = {"latest": 0}

    def replace(source, destination):
        if destination.name == "latest.npz":
            count["latest"] += 1
            if count["latest"] == 2:  # epoch 2's latest
                raise OSError(errno.ENOSPC, "No space left on device")
        real(source, destination)

    monkeypatch.setattr(ckpt, "_replace", replace)
    from nnlab.training.events import MemorySink
    memory = MemorySink()
    with pytest.raises(TrainingFailed) as caught:
        fit(config, create_backend(config), tmp_path, memory=memory)
    assert caught.value.phase == "checkpoint" and caught.value.epoch == 2
    failed = memory.events[-1]
    assert failed.type == EventType.TRAINING_FAILED
    assert failed.data["phase"] == "checkpoint"
    # best of epoch 2 was published before latest failed; latest is still epoch 1.
    assert failed.data["last_checkpoint_epoch"] == 2
    latest = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert latest.epochs_completed == 1
    assert listing(tmp_path / "checkpoints") == ["best.npz", "latest.npz"]


def test_interrupt_while_saving_aborts_without_a_new_checkpoint(tmp_path, monkeypatch):
    config = make_config(epochs=3)
    real = ckpt._sync_fd
    calls = {"n": 0}

    def sync(fd):
        calls["n"] += 1
        if calls["n"] == 5:  # third file: epoch 2's best (2 syncs per file)
            raise KeyboardInterrupt
        return real(fd)

    monkeypatch.setattr(ckpt, "_sync_fd", sync)
    from nnlab.training.events import MemorySink
    memory = MemorySink()
    with pytest.raises(KeyboardInterrupt):
        fit(config, create_backend(config), tmp_path, memory=memory)
    assert memory.events[-1].data == {"epoch": 2, "step": 12, "last_checkpoint_epoch": 1,
                                      "abort": True}
    assert read_checkpoint(tmp_path / "checkpoints/latest.npz").epochs_completed == 1
    assert read_checkpoint(tmp_path / "checkpoints/best.npz").epochs_completed == 1
    assert listing(tmp_path / "checkpoints") == ["best.npz", "latest.npz"]


def test_writer_needs_an_existing_run_directory(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        CheckpointWriter(tmp_path / "missing")
