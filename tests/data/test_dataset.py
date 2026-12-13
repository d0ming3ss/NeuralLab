import copy
import dataclasses
import hashlib
import itertools
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nnlab.data import (
    DataError,
    Dataset,
    Split,
    build_dataset,
    class_counts,
    split_sizes,
    stratified_split_indices,
)
from nnlab.training.config import DataConfig
from nnlab.training.seeding import RandomStreams

SRC = Path(__file__).resolve().parents[2] / "src"


def blobs_config(**changes):
    values = dict(
        kind="gaussian_blobs", num_samples=101, num_features=4, num_classes=3,
        noise=0.5, separation=3.0,
    )
    return DataConfig(**{**values, **changes})


def spirals_config(**changes):
    values = dict(kind="spirals", num_samples=101, num_features=2, num_classes=3, noise=0.05)
    return DataConfig(**{**values, **changes})


def streams(data_seed=0, seed=0):
    return RandomStreams(seed=seed, data_seed=data_seed)


def arrays(dataset):
    return [a for _, s in dataset.splits() for a in (s.X, s.y, s.indices)]


def assert_same_arrays(first, second):
    for a, b in zip(arrays(first), arrays(second), strict=True):
        np.testing.assert_array_equal(a, b)


# --- split sizes ------------------------------------------------------------


@pytest.mark.parametrize(
    "num_samples, fractions, expected",
    [
        (100, (0.7, 0.15, 0.15), (70, 15, 15)),
        (101, (0.7, 0.15, 0.15), (71, 15, 15)),
        (10, (0.7, 0.15, 0.15), (7, 2, 1)),  # val and test tie; val comes first
        (103, (0.7, 0.15, 0.15), (72, 16, 15)),
        (10, (1 / 3, 1 / 3, 1 / 3), (4, 3, 3)),
        (11, (1 / 3, 1 / 3, 1 / 3), (4, 4, 3)),
        (7, (0.5, 0.25, 0.25), (3, 2, 2)),
    ],
)
def test_split_sizes(num_samples, fractions, expected):
    assert split_sizes(num_samples, fractions) == expected


def test_split_sizes_always_sum_to_n_and_stay_within_one_of_the_quota():
    for fractions in [(0.7, 0.15, 0.15), (0.6, 0.2, 0.2), (0.8, 0.1, 0.1), (0.34, 0.33, 0.33)]:
        for n in range(1, 400):
            sizes = split_sizes(n, fractions)
            assert sum(sizes) == n
            assert all(abs(s - n * f) < 1 for s, f in zip(sizes, fractions))


@pytest.mark.parametrize(
    "fractions", [(0.7, 0.3), (0.7, 0.2, 0.2), (1.0, 0.0, 0.0), (1.2, -0.1, -0.1), "abc"]
)
def test_invalid_fractions(fractions):
    with pytest.raises(DataError, match="split_fractions"):
        split_sizes(100, fractions)


# --- stratified splitting ---------------------------------------------------


def test_stratification_holds_for_every_small_case():
    """Partition, balance within one per split and every class present, or a clear error."""
    fraction_sets = [(0.7, 0.15, 0.15), (0.5, 0.3, 0.2), (1 / 3, 1 / 3, 1 / 3)]
    for num_classes, fractions in itertools.product([2, 3, 5, 7], fraction_sets):
        for n in range(num_classes, 20 * num_classes):
            y = np.repeat(np.arange(num_classes), class_counts(n, num_classes))
            sizes = split_sizes(n, fractions)

            def split():
                return stratified_split_indices(
                    y, num_classes=num_classes, fractions=fractions, rng=streams().split()
                )

            if min(sizes) < num_classes:
                with pytest.raises(DataError, match="split_fractions"):
                    split()
                continue
            parts = split()
            assert tuple(map(len, parts)) == sizes
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))
            for part in parts:
                counts = np.bincount(y[part], minlength=num_classes)
                assert counts.min() >= 1 and counts.max() - counts.min() <= 1


def test_larger_classes_may_be_anywhere():
    y = np.array([0] * 10 + [1] * 11 + [2] * 10 + [3] * 11)
    parts = stratified_split_indices(
        y, num_classes=4, fractions=(0.6, 0.2, 0.2), rng=streams().split()
    )
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(y.size))
    for part in parts:
        assert np.ptp(np.bincount(y[part], minlength=4)) <= 1


@pytest.mark.parametrize(
    "y, message",
    [
        (np.array([0] * 20 + [1] * 10), "differ by at most one"),
        (np.array([0.0, 1.0] * 10), "int64"),
        (np.array([0, 2] * 10), "lie in"),
        (np.zeros((10, 2), dtype=np.int64), "shape"),
        ([0, 1] * 10, "int64"),
    ],
)
def test_split_rejects_bad_labels(y, message):
    with pytest.raises(DataError, match=message):
        stratified_split_indices(
            y, num_classes=2, fractions=(0.6, 0.2, 0.2), rng=streams().split()
        )


def test_exact_validation_catches_what_the_config_check_cannot():
    """A duck-typed spec skips DataConfig; the data layer must still refuse."""
    spec = SimpleNamespace(
        kind="spirals", num_samples=12, num_features=2, num_classes=3, noise=0.0,
        separation=None, split_fractions=(0.7, 0.15, 0.15), dtype="float32",
    )
    with pytest.raises(DataError, match="the val split gets 2 of 12 samples"):
        build_dataset(spec, streams())


@pytest.mark.parametrize(
    "change, field",
    [
        ({"kind": "moons"}, "data.kind"),
        ({"separation": None}, "data.separation"),
        ({"kind": "spirals"}, "data.separation"),
        ({"kind": "spirals", "separation": None, "num_features": 3}, "data.num_features"),
        ({"num_classes": 1}, "data.num_classes"),
        ({"kind": "spirals", "separation": None, "num_features": 2.0}, "data.num_features"),
    ],
)
def test_incompatible_specs(change, field):
    spec = SimpleNamespace(**{**dataclasses.asdict(blobs_config()), **change})
    with pytest.raises(DataError, match=field):
        build_dataset(spec, streams())


# --- building ---------------------------------------------------------------


@pytest.mark.parametrize("config", [blobs_config(), spirals_config()], ids=lambda c: c.kind)
def test_built_dataset(config):
    dataset = build_dataset(config, streams())
    assert (dataset.num_features, dataset.num_classes) == (config.num_features, 3)
    assert dataset.num_samples == 101
    assert [len(s) for _, s in dataset.splits()] == [71, 15, 15]
    for _, split in dataset.splits():
        assert split.X.shape == (len(split), config.num_features)
        assert split.y.shape == (len(split),) and split.X.dtype == np.float32
        assert set(split.y.tolist()) == {0, 1, 2}
        assert np.isfinite(split.X).all()
    rows = np.concatenate([s.X for _, s in dataset.splits()])
    assert np.unique(rows, axis=0).shape[0] == 101  # no sample in two splits


@pytest.mark.parametrize("config", [blobs_config(), spirals_config()], ids=lambda c: c.kind)
def test_splits_hold_the_generated_rows_at_their_indices(config):
    from nnlab.data.dataset import _generate

    dataset = build_dataset(config, streams())
    X, y, _ = _generate(config, streams().data())
    for _, split in dataset.splits():
        np.testing.assert_array_equal(split.X, X[split.indices])
        np.testing.assert_array_equal(split.y, y[split.indices])


def test_training_seed_has_no_effect_and_data_seed_does():
    base = build_dataset(blobs_config(), streams(data_seed=3, seed=1))
    same = build_dataset(blobs_config(), streams(data_seed=3, seed=2))
    assert_same_arrays(base, same)
    assert base.fingerprint == same.fingerprint
    other = build_dataset(blobs_config(), streams(data_seed=4, seed=1))
    assert not np.array_equal(base.train.X, other.train.X)
    assert not np.array_equal(base.train.indices, other.train.indices)
    assert base.fingerprint != other.fingerprint


def test_split_assignment_does_not_depend_on_what_generation_drew():
    """Different numbers of draws from the data stream, same split stream."""
    datasets = [
        build_dataset(config, streams())
        for config in (blobs_config(), blobs_config(num_features=50, noise=2.0), spirals_config())
    ]
    for other in datasets[1:]:
        for (_, a), (_, b) in zip(datasets[0].splits(), other.splits()):
            np.testing.assert_array_equal(a.indices, b.indices)


def test_provenance_records_what_reproduces_the_data():
    dataset = build_dataset(spirals_config(), streams(data_seed=9, seed=1234))
    record = dataset.provenance
    assert record["data"]["kind"] == "spirals" and record["data"]["separation"] is None
    assert record["generator"] == {"version": 1, "turns": 1.5, "min_radius": 0.05}
    assert record["split"] == {
        "algorithm": "stratified-largest-remainder-v1", "sizes": [71, 15, 15],
    }
    assert record["random"]["data_seed"] == 9
    assert set(record["random"]["streams"]) == {"data", "split"}
    assert "1234" not in dataset.provenance_json  # the training seed
    assert dataset.numpy_version == np.__version__

    rebuilt = build_dataset(
        DataConfig(**record["data"]), streams(data_seed=record["random"]["data_seed"])
    )
    assert rebuilt.fingerprint == dataset.fingerprint
    record["data"]["noise"] = 99.0  # a returned copy, not the stored record
    assert dataset.provenance["data"]["noise"] == 0.05


# --- immutability -----------------------------------------------------------


def assert_locked(array):
    assert not array.flags.writeable
    with pytest.raises(ValueError):
        array[0] = 0
    with pytest.raises(ValueError):
        array.flags.writeable = True
    with pytest.raises(ValueError):
        array[:1].setflags(write=True)


def test_arrays_are_read_only_and_cannot_be_unlocked():
    dataset = build_dataset(blobs_config(), streams())
    for array in arrays(dataset):
        assert_locked(array)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dataset.train.X = np.zeros((1, 4))
    with pytest.raises(dataclasses.FrozenInstanceError):
        dataset.fingerprint = "x"


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, copy.copy, lambda d: pickle.loads(pickle.dumps(d))]
)
def test_copies_stay_read_only(duplicate):
    dataset = build_dataset(blobs_config(), streams())
    other = duplicate(dataset)
    assert other.fingerprint == dataset.fingerprint
    assert_same_arrays(dataset, other)
    for array in arrays(other):
        assert_locked(array)


def test_split_does_not_alias_the_caller_arrays():
    X = np.zeros((4, 2), dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    indices = np.arange(4)
    split = Split(X[:], y, indices)
    X[0, 0], y[0], indices[0] = 7, 7, 7
    assert split.X[0, 0] == 0 and split.y[0] == 0 and split.indices[0] == 0
    assert X.flags.writeable  # the caller's array is left alone


# --- validation of splits and datasets --------------------------------------


def good_split_arrays():
    return dict(X=np.zeros((4, 2), dtype=np.float32), y=np.array([0, 1, 0, 1]),
                indices=np.arange(4))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"X": np.zeros((4, 2), dtype=np.int64)}, "float32 or float64"),
        ({"X": np.zeros((4, 2), dtype=np.float16)}, "float32 or float64"),
        ({"X": np.zeros((4, 2), dtype=">f4")}, "float32 or float64"),
        ({"X": [[0.0, 0.0]] * 4}, "float32 or float64"),
        ({"X": np.ma.zeros((4, 2))}, "float32 or float64"),
        ({"X": np.zeros(4, dtype=np.float32)}, "shape"),
        ({"X": np.zeros((4, 0), dtype=np.float32)}, "shape"),
        ({"X": np.zeros((0, 2), dtype=np.float32)}, "shape"),
        ({"X": np.full((4, 2), np.nan, dtype=np.float32)}, "NaN or infinite"),
        ({"X": np.full((4, 2), np.inf)}, "NaN or infinite"),
        ({"y": np.array([0.0, 1.0, 0.0, 1.0])}, "y must be an int64"),
        ({"y": np.array([0, 1, 0, 1], dtype=np.int32)}, "y must be an int64"),
        ({"y": np.array([True, False, True, False])}, "y must be an int64"),
        ({"y": np.array([0, 1, -1, 1])}, "y must be non-negative"),
        ({"indices": np.array([0, 1, -1, 2])}, "indices must be non-negative"),
        ({"y": np.array([0, 1, 0])}, "y must have shape"),
        ({"y": np.zeros((4, 1), dtype=np.int64)}, "y must have shape"),
        ({"indices": np.array([0, 1, 1, 2])}, "duplicates"),
        ({"indices": np.arange(3)}, "indices must have shape"),
    ],
)
def test_malformed_split(change, message):
    with pytest.raises(DataError, match=message):
        Split(**{**good_split_arrays(), **change})


def hand_built(*, X_dtype=np.float32, num_features=2, edit=None, **overrides):
    """A tiny dataset with known contents: sizes (6, 2, 2), two classes."""
    parts = {}
    start = 0
    for name, size in (("train", 6), ("val", 2), ("test", 2)):
        rows = np.arange(start, start + size)
        parts[name] = dict(
            X=np.repeat(rows[:, None], num_features, axis=1).astype(X_dtype),
            y=rows % 2,
            indices=rows.copy(),
        )
        start += size
    if edit:
        edit(parts)
    values = dict(
        **{name: Split(**p) for name, p in parts.items()},
        num_classes=2,
        split_fractions=(0.6, 0.2, 0.2),
        provenance_json='{"source": "test"}',
    )
    return Dataset(**{**values, **overrides})


def set_item(split, array, index, value):
    def edit(parts):
        parts[split][array][index] = value

    return edit


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"edit": set_item("val", "y", 1, 0)}, "val split has no sample of class"),
        ({"edit": set_item("val", "y", 1, 2)}, "val.y must lie in"),
        ({"edit": set_item("test", "indices", 0, 0)}, "partition"),
        ({"edit": set_item("test", "indices", 1, 10)}, "partition"),
        ({"num_classes": 3}, "no sample of class"),
        ({"split_fractions": (0.8, 0.1, 0.1)}, "split sizes"),
        ({"provenance_json": "[1]"}, "provenance_json"),
        ({"provenance_json": '{"a": NaN}'}, "provenance_json"),
        ({"provenance_json": {"a": 1}}, "provenance_json"),
        ({"val": None}, "val must be a Split"),
    ],
)
def test_malformed_dataset(kwargs, message):
    with pytest.raises(DataError, match=message):
        hand_built(**kwargs)


@pytest.mark.parametrize("change", ["features", "dtype"])
def test_splits_must_agree(change):
    X = np.zeros((2, 3 if change == "features" else 2),
                 dtype=np.float64 if change == "dtype" else np.float32)
    with pytest.raises(DataError, match="val.X differs"):
        hand_built(val=Split(X, np.array([0, 1]), np.array([6, 7])))


# --- fingerprint ------------------------------------------------------------


def test_fingerprint_matches_the_documented_format():
    dataset = hand_built()
    layout, payloads, start = [], [], 0
    for name, split in dataset.splits():
        size = len(split)
        layout.append({
            "name": name, "start": start, "stop": start + size,
            "arrays": [
                {"name": "X", "dtype": "<f4", "shape": [size, 2]},
                {"name": "y", "dtype": "<i8", "shape": [size]},
                {"name": "indices", "dtype": "<i8", "shape": [size]},
            ],
        })
        payloads += [split.X.astype("<f4").tobytes(), split.y.astype("<i8").tobytes(),
                     split.indices.astype("<i8").tobytes()]
        start += size
    header = json.dumps(
        {"format": "nnlab-dataset-v1", "num_classes": 2, "split_fractions": [0.6, 0.2, 0.2],
         "provenance": {"source": "test"}, "splits": layout},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    expected = hashlib.sha256(
        b"".join(len(r).to_bytes(8, "little") + r for r in [header, *payloads])
    ).hexdigest()
    assert dataset.fingerprint == "sha256:" + expected


def test_identical_inputs_give_identical_fingerprints():
    assert hand_built().fingerprint == hand_built().fingerprint
    # Provenance is compared as data, not as text.
    assert (hand_built(provenance_json='{"a":1,"b":2}').fingerprint
            == hand_built(provenance_json='{ "b": 2, "a": 1 }').fingerprint)
    # The NumPy version is information only.
    assert hand_built(numpy_version="0.0").fingerprint == hand_built().fingerprint


def swap_rows(split, array):
    def edit(parts):
        parts[split][array][[0, 1]] = parts[split][array][[1, 0]]

    return edit


@pytest.mark.parametrize(
    "kwargs",
    [
        {"edit": set_item("train", "X", (0, 0), 0.5)},
        {"edit": set_item("test", "X", (1, 1), -9.0)},
        {"edit": swap_rows("train", "y")},
        {"edit": swap_rows("train", "indices")},
        {"X_dtype": np.float64},
        {"num_features": 3},
        {"provenance_json": '{"source": "other"}'},
        {"split_fractions": (0.61, 0.2, 0.19)},
    ],
    ids=["X-train", "X-test", "labels", "indices", "dtype", "shape", "provenance", "fractions"],
)
def test_any_change_changes_the_fingerprint(kwargs):
    assert hand_built(**kwargs).fingerprint != hand_built().fingerprint


def test_same_bytes_with_another_shape_and_dtype_are_distinguished():
    def zeros(shape, dtype):
        def edit(parts):
            for part in parts.values():
                part["X"] = np.zeros((len(part["y"]), shape), dtype=dtype)

        return edit

    narrow = hand_built(edit=zeros(2, np.float32))
    wide = hand_built(edit=zeros(1, np.float64))
    assert narrow.train.X.tobytes() == wide.train.X.tobytes()
    assert narrow.fingerprint != wide.fingerprint


@pytest.mark.parametrize(
    "config",
    [blobs_config(noise=0.6), blobs_config(separation=3.5), blobs_config(dtype="float64"),
     blobs_config(num_samples=102), blobs_config(split_fractions=(0.6, 0.2, 0.2))],
)
def test_every_relevant_setting_changes_the_fingerprint(config):
    base = build_dataset(blobs_config(), streams())
    assert build_dataset(config, streams()).fingerprint != base.fingerprint


def test_fingerprint_is_stable_across_processes():
    code = (
        "from nnlab.data import build_dataset\n"
        "from nnlab.training.config import DataConfig\n"
        "from nnlab.training.seeding import RandomStreams\n"
        "config = DataConfig(kind='gaussian_blobs', num_samples=101, num_features=4,\n"
        "                    num_classes=3, noise=0.5, separation=3.0)\n"
        "print(build_dataset(config, RandomStreams(seed=0, data_seed=0)).fingerprint)\n"
    )
    expected = build_dataset(blobs_config(), streams()).fingerprint
    for hash_seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
            env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "PYTHONHASHSEED": hash_seed},
        )
        assert result.stdout.strip() == expected
