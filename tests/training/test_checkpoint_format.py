"""Checkpoint format: round trip, safe loading, integrity, schema and consistency checks.

Data as in test_trainer: 60 samples -> train 42 (6 batches of 8), val 9, test 9.
"""

import dataclasses
import io
import json

import numpy as np
import pytest
from checkpoint_helpers import fit, repack, unpack
from trainer_fakes import make_config, make_dataset

import nnlab.training.checkpoint as ckpt
from nnlab.backends import create_backend
from nnlab.training.checkpoint import CheckpointWriter, decode_checkpoint, read_checkpoint
from nnlab.training.environment import describe_environment
from nnlab.training.errors import CheckpointError
from nnlab.training.seeding import RandomStreams


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A completed 3-epoch Adam run with checkpoints. Returns (config, backend, result, dir).

    Shared by the module: tests only read it (and fail loudly if they change it).
    """
    directory = tmp_path_factory.mktemp("run")
    config = make_config(epochs=3)
    backend = create_backend(config)
    result, events, _ = fit(config, backend, directory)
    return config, backend, result, directory / "checkpoints"


def latest_bytes(run) -> bytes:
    return (run[3] / "latest.npz").read_bytes()


# --- round trip -----------------------------------------------------------------


def test_round_trip_restores_every_array_bit_for_bit(run):
    config, backend, result, directory = run
    checkpoint = read_checkpoint(directory / "latest.npz")
    live = backend.state_dict()
    assert set(checkpoint.state.arrays) == set(live.arrays)
    assert {n for n in live.arrays if n.startswith("optimizer.")} == {
        f"optimizer.{s}.{p}" for s in "mv" for p in ("W1", "b1", "W2", "b2")}
    for name, array in live.arrays.items():
        stored = checkpoint.state.arrays[name]
        assert stored.dtype == array.dtype and stored.shape == array.shape
        assert stored.tobytes() == array.tobytes()
    assert dict(checkpoint.state.meta["optimizer"]) == {
        "name": "adam", "learning_rate": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,
        "t": 18}


def test_round_trip_restores_progress_history_and_selector(run):
    config, backend, result, directory = run
    checkpoint = read_checkpoint(directory / "latest.npz")
    assert (checkpoint.kind, checkpoint.status, checkpoint.epochs_completed) == ("latest", "completed", 3)
    assert (checkpoint.step, checkpoint.samples_seen) == (result.steps, result.samples_seen) == (18, 126)
    assert checkpoint.baseline == result.baseline
    assert [dict(entry) for entry in checkpoint.history] == [vars(r) for r in result.history]
    assert checkpoint.selector["best_epoch"] == result.best_epoch
    assert checkpoint.selector["best_value"] == result.best_value


def test_metadata_records_config_hashes_dataset_seeds_and_environment(run):
    config, backend, result, directory = run
    checkpoint = read_checkpoint(directory / "latest.npz")
    dataset = make_dataset(config)
    assert checkpoint.config == config
    assert checkpoint.config_hash == config.config_hash()
    assert checkpoint.trajectory_hash == config.trajectory_hash()
    assert checkpoint.config_hash != checkpoint.trajectory_hash != checkpoint.dataset_fingerprint
    assert checkpoint.dataset_fingerprint == dataset.fingerprint
    assert dict(checkpoint.dataset_sizes) == {"train": 42, "val": 9, "test": 9}
    meta = checkpoint.meta
    assert meta["format"] == "nnlab-checkpoint" and meta["format_version"] == 1
    assert meta["seeds"] == RandomStreams.from_config(config).describe()
    assert meta["ordering"] == {"stream": "shuffle", "next_epoch": 4, "shuffle": True,
                                "batch_size": 8, "drop_last": False}
    assert meta["dataset"]["generator_version"] == 1
    assert checkpoint.environment == describe_environment()
    assert checkpoint.backend_description == json.loads(json.dumps(backend.describe()))


def test_private_paths_are_not_stored(tmp_path):
    config = make_config(epochs=1)
    config = dataclasses.replace(config, checkpoint=dataclasses.replace(
        config.checkpoint, root_dir="/Users/somebody/private/runs"))
    fit(config, create_backend(config), tmp_path)
    data = (tmp_path / "checkpoints/latest.npz").read_bytes()
    assert b"somebody" not in data and b"/Users" not in data
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    assert checkpoint.config.checkpoint.root_dir == "<path>"
    assert checkpoint.config_redactions == ("checkpoint.root_dir",)
    assert checkpoint.config_hash == config.config_hash()  # the real hash is kept
    assert checkpoint.trajectory_hash == config.trajectory_hash()  # and still reproducible


@pytest.mark.parametrize("optimizer, dtype", [("sgd", "float32"), ("adam", "float64")])
def test_round_trip_for_sgd_and_float64(tmp_path, optimizer, dtype):
    config = make_config(epochs=2, optimizer=optimizer)
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, dtype=dtype))
    backend = create_backend(config)
    fit(config, backend, tmp_path)
    checkpoint = read_checkpoint(tmp_path / "checkpoints/latest.npz")
    for name, array in backend.state_dict().arrays.items():
        assert checkpoint.state.arrays[name].dtype == np.dtype(dtype)
        assert checkpoint.state.arrays[name].tobytes() == array.tobytes()
    if optimizer == "sgd":
        assert not any(n.startswith("optimizer.") for n in checkpoint.state.arrays)


def test_loaded_state_is_read_only_and_shares_no_memory_with_the_backend(run):
    config, backend, result, directory = run
    checkpoint = read_checkpoint(directory / "latest.npz")
    live = backend.state_dict()
    for name, array in checkpoint.state.arrays.items():
        assert not array.flags.writeable
        assert not np.shares_memory(array, live.arrays[name])


# --- no pickle --------------------------------------------------------------------


def test_reading_uses_allow_pickle_false(run, monkeypatch):
    calls = []
    original = np.load

    def spy(*args, **kwargs):
        calls.append(kwargs.get("allow_pickle"))
        return original(*args, **kwargs)

    monkeypatch.setattr(ckpt.np, "load", spy)
    read_checkpoint(run[3] / "latest.npz")
    assert calls == [False]


def test_object_arrays_are_never_unpickled(run):
    meta, arrays = unpack(latest_bytes(run))
    buffer = io.BytesIO()
    np.savez(buffer, **arrays, evil=np.array([{"a": 1}], dtype=object),
             __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    with pytest.raises(CheckpointError, match="could not be read"):
        decode_checkpoint(buffer.getvalue())


def test_compressed_members_are_rejected(run):
    meta, arrays = unpack(latest_bytes(run))
    with pytest.raises(CheckpointError, match="uncompressed"):
        decode_checkpoint(repack(meta, arrays, compress=True))


# --- integrity ----------------------------------------------------------------------


def test_repack_helper_reproduces_a_valid_file(run):
    meta, arrays = unpack(latest_bytes(run))
    decode_checkpoint(repack(meta, arrays))  # the corruption tests below start from this


@pytest.mark.parametrize("where", ["array", "meta"])
def test_a_flipped_byte_is_detected(run, where):
    data = bytearray(latest_bytes(run))
    meta, arrays = unpack(bytes(data))
    if where == "array":
        needle = arrays["model.W1"].tobytes()[:16]
    else:
        needle = b'"run_id":"test-run"'
    offset = bytes(data).index(needle) + 10
    data[offset] ^= 0x01
    with pytest.raises(CheckpointError):
        decode_checkpoint(bytes(data))


def test_array_bytes_changed_with_a_valid_zip_fail_the_sha256(run):
    meta, arrays = unpack(latest_bytes(run))
    arrays["model.W1"] = arrays["model.W1"].copy()
    arrays["model.W1"][0, 0] += 1
    with pytest.raises(CheckpointError, match="sha256"):
        decode_checkpoint(repack(meta, arrays, rehash_arrays=False))


def test_metadata_changed_without_its_hash_is_rejected(run):
    meta, arrays = unpack(latest_bytes(run))
    meta["progress"]["samples_seen"] += 1
    with pytest.raises(CheckpointError, match="content_sha256"):
        decode_checkpoint(repack(meta, arrays, rehash_meta=False))


@pytest.mark.parametrize("data", [b"", b"not a zip file", b"PK\x03\x04garbage"])
def test_garbage_is_rejected(data):
    with pytest.raises(CheckpointError):
        decode_checkpoint(data)


def test_truncated_file_is_rejected(run):
    data = latest_bytes(run)
    for cut in (10, len(data) // 2, len(data) - 1):
        with pytest.raises(CheckpointError):
            decode_checkpoint(data[:cut])


def test_missing_file_is_a_checkpoint_error(tmp_path):
    with pytest.raises(CheckpointError, match="could not read"):
        read_checkpoint(tmp_path / "nothing.npz")


# --- schema -------------------------------------------------------------------------


@pytest.mark.parametrize("key, value, match", [
    ("format", "something-else", "not an nnlab-checkpoint"),
    ("format_version", 2, "format_version 2 is not supported"),
    ("format_version", True, "not supported"),
    ("kind", "middle", "kind"),
    ("status", "paused", "status"),
    ("run_id", "../etc", "run_id"),
    ("created", "yesterday", "created"),
])
def test_invalid_header_values(run, key, value, match):
    meta, arrays = unpack(latest_bytes(run))
    meta[key] = value
    with pytest.raises(CheckpointError, match=match):
        decode_checkpoint(repack(meta, arrays))


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_metadata_keys_must_be_exact(run, change):
    meta, arrays = unpack(latest_bytes(run))
    if change == "missing":
        del meta["environment"]
    else:
        meta["comment"] = "hello"
    with pytest.raises(CheckpointError, match="missing key|unknown key"):
        decode_checkpoint(repack(meta, arrays))


@pytest.mark.parametrize("meta_bytes, match", [
    (b"\xff\xfe", "not valid JSON"),
    (b"[1, 2]", "JSON object"),
    (b'{"format": NaN}', "finite"),
    (b'{"format": 1, "format": 2}', "duplicate"),
])
def test_malformed_metadata_json(run, meta_bytes, match):
    meta, arrays = unpack(latest_bytes(run))
    with pytest.raises(CheckpointError, match=match):
        decode_checkpoint(repack(meta, arrays, meta_bytes=meta_bytes))


def test_metadata_must_be_uint8(run):
    meta, arrays = unpack(latest_bytes(run))
    buffer = io.BytesIO()
    np.savez(buffer, **arrays, __meta__=np.frombuffer(json.dumps(meta).encode(), np.uint8)
             .astype(np.int16))
    with pytest.raises(CheckpointError, match="uint8"):
        decode_checkpoint(buffer.getvalue())


def test_missing_metadata_member(run):
    _, arrays = unpack(latest_bytes(run))
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    with pytest.raises(CheckpointError, match="no __meta__"):
        decode_checkpoint(buffer.getvalue())


# --- arrays ---------------------------------------------------------------------------


def test_missing_array_is_rejected(run):
    meta, arrays = unpack(latest_bytes(run))
    del arrays["optimizer.v.W2"]
    with pytest.raises(CheckpointError, match=r"missing \['optimizer.v.W2'\]"):
        decode_checkpoint(repack(meta, arrays, rehash_arrays=False))


def test_unlisted_array_is_rejected(run):
    meta, arrays = unpack(latest_bytes(run))
    arrays["model.extra"] = np.zeros(3, np.float32)
    with pytest.raises(CheckpointError, match=r"unlisted \['model.extra'\]"):
        decode_checkpoint(repack(meta, arrays, rehash_arrays=False))


def test_shape_differing_from_metadata(run):
    meta, arrays = unpack(latest_bytes(run))
    meta["arrays"]["model.b1"]["shape"] = [9]
    with pytest.raises(CheckpointError, match="shape"):
        decode_checkpoint(repack(meta, arrays, rehash_arrays=False))


def test_dtype_differing_from_metadata(run):
    meta, arrays = unpack(latest_bytes(run))
    meta["arrays"]["model.b1"]["dtype"] = "<f8"
    with pytest.raises(CheckpointError, match="stored as <f4"):
        decode_checkpoint(repack(meta, arrays, rehash_arrays=False))


@pytest.mark.parametrize("dtype", [np.complex64, ">f4"])
def test_unsupported_or_big_endian_dtypes(run, dtype):
    meta, arrays = unpack(latest_bytes(run))
    arrays["model.b1"] = arrays["model.b1"].astype(dtype)
    with pytest.raises(CheckpointError, match="unsupported dtype"):
        decode_checkpoint(repack(meta, arrays))


def test_optimizer_array_must_match_its_parameter(run):
    meta, arrays = unpack(latest_bytes(run))
    arrays["optimizer.m.W1"] = np.zeros((2, 2), np.float32)
    with pytest.raises(CheckpointError, match="optimizer.m.W1 does not match a parameter"):
        decode_checkpoint(repack(meta, arrays))


def test_invalid_array_name(run):
    meta, arrays = unpack(latest_bytes(run))
    arrays["weights"] = arrays.pop("model.W1")
    with pytest.raises(CheckpointError, match="not a checkpoint array name"):
        decode_checkpoint(repack(meta, arrays))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ["model.W2", "optimizer.v.b1"])
def test_non_finite_values_are_rejected(run, name, value):
    meta, arrays = unpack(latest_bytes(run))
    arrays[name] = arrays[name].copy()
    arrays[name].flat[0] = value
    with pytest.raises(CheckpointError, match="NaN or infinity"):
        decode_checkpoint(repack(meta, arrays))


# --- consistency of the stored run ------------------------------------------------------


def corrupt(run, change, **repack_options):
    meta, arrays = unpack(latest_bytes(run))
    change(meta)
    return lambda: decode_checkpoint(repack(meta, arrays, **repack_options))


@pytest.mark.parametrize("change, match", [
    (lambda m: m["progress"].update(step=17), "progress.step"),
    (lambda m: m["progress"].update(samples_seen=125), "samples_seen"),
    (lambda m: m["progress"]["history"].pop(), "every completed epoch"),
    (lambda m: m["progress"].update(epochs_completed=2), "every completed epoch"),
    (lambda m: m["progress"]["history"][1].update(epoch=5), "must be epoch 2"),
    (lambda m: m["progress"]["history"][1]["train"].update(correct=1), "derived values"),
    (lambda m: m["progress"]["history"][1].update(improved=not m["progress"]["history"][1]["improved"]),
     "model selection"),
    (lambda m: m["progress"]["selector"].update(bad_rounds=7), "progress.selector"),
    (lambda m: m["progress"]["history"][1].update(val=None), "should have been validated"),
    (lambda m: m.update(status="running"), "status 'running'"),
    (lambda m: m["backend"]["state_meta"]["optimizer"].update(t=5), "step counter"),
    (lambda m: m["ordering"].update(next_epoch=3), "ordering"),
    (lambda m: m["seeds"].update(seed=99), "seeds"),
    (lambda m: m["config"]["optimizer"].update(learning_rate=0.5), "trajectory_hash"),
    (lambda m: m["config"]["training"].update(epochs=9), "config_hash"),
    (lambda m: m["config"].update(unknown=1), "stored configuration is invalid"),
    (lambda m: m["config_redactions"].append("seed"), "config_redactions"),
    (lambda m: m["dataset"].update(fingerprint="sha256:xyz"), "dataset.fingerprint"),
    (lambda m: m["dataset"]["sizes"].update(val=0), "dataset.sizes.val"),
    (lambda m: m["progress"].update(baseline={"split": "val"}), "baseline"),
])
def test_inconsistent_progress_is_rejected(run, change, match):
    with pytest.raises(CheckpointError, match=match):
        corrupt(run, change)()


def test_a_partial_epoch_is_rejected_even_with_matching_counters(run):
    """Epoch 3 recorded as only 4 of its 6 batches, with step and samples_seen adjusted to fit."""
    def partial(meta):
        record = meta["progress"]["history"][2]["train"]
        record.update(samples=32, batches=4, correct=min(record["correct"], 32))
        record["accuracy"] = record["correct"] / 32
        record["samples_per_s"] = 32 / record["duration_s"]
        meta["progress"]["step"] -= 2
        meta["progress"]["samples_seen"] -= 10
        meta["backend"]["state_meta"]["optimizer"]["t"] -= 2
    with pytest.raises(CheckpointError, match="not a complete epoch"):
        corrupt(run, partial)()


def test_epoch_numbers_must_be_integers(run):
    with pytest.raises(CheckpointError, match="must be epoch 1"):
        corrupt(run, lambda m: m["progress"]["history"][0].update(epoch=1.0))()


def test_backend_state_meta_must_be_json_object_data(run):
    with pytest.raises(CheckpointError, match="backend"):
        corrupt(run, lambda m: m["backend"].update(state_meta=[1, 2]))()


def test_encoding_refuses_states_it_could_not_read_back(run):
    config, backend, result, directory = run
    checkpoint = read_checkpoint(directory / "latest.npz")
    from nnlab.training.backend import BackendState
    from nnlab.training.checkpoint import Progress, encode_checkpoint

    bad_state = BackendState(arrays={**checkpoint.state.arrays,
                                     "model.W1": np.full((4, 8), np.nan, np.float32)},
                             meta=checkpoint.state.meta)
    progress = Progress(status="completed", epochs_completed=3, step=18, samples_seen=126,
                        baseline=result.baseline, history=result.history,
                        selector=checkpoint.selector)
    with pytest.raises(CheckpointError, match="NaN"):
        encode_checkpoint(kind="latest", run_id="test-run", config=config,
                          dataset_fingerprint=checkpoint.dataset_fingerprint,
                          dataset_sizes=checkpoint.dataset_sizes,
                          backend_description=backend.describe(), state=bad_state,
                          progress=progress)


def test_writer_refuses_bytes_of_another_kind(run, tmp_path):
    data = (run[3] / "best.npz").read_bytes()
    before = latest_bytes(run)
    with pytest.raises(CheckpointError, match="cannot be saved as 'latest'"):
        CheckpointWriter(tmp_path).write("latest", data)
    assert latest_bytes(run) == before
    assert sorted(p.name for p in run[3].iterdir()) == ["best.npz", "latest.npz"]
