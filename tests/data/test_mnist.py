"""MNIST pipeline: file verification, IDX parsing, split, normalization, provenance."""

import gzip
import math
from fractions import Fraction

import numpy as np
import pytest
from mnist_fixture import REAL_DATA_DIR, TEST, TRAIN, VAL, idx_bytes, use_layout, write_fake_mnist

from nnlab.data import DataError, build_dataset, mnist
from nnlab.inference import Flatten, Normalize, ToFloat
from nnlab.training.config import (
    MNIST_NUM_CLASSES,
    MNIST_NUM_FEATURES,
    MNIST_NUM_SAMPLES,
    MNIST_SPLIT_FRACTIONS,
    DataConfig,
    RunConfig,
)
from nnlab.training.seeding import RandomStreams


def mnist_config(seed=7, dtype="float32", data_seed=None):
    return RunConfig.from_dict({
        "schema_version": 1, "seed": seed, "data_seed": data_seed,
        "data": {"kind": "mnist", "dtype": dtype},
        "model": {"layer_sizes": [784, 16, 10]},
        "optimizer": {"name": "adam", "learning_rate": 0.001},
        "training": {"epochs": 1, "batch_size": 32},
    })


def build(config, data_dir):
    return build_dataset(config.data, RandomStreams.from_config(config), data_dir=data_dir)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    layout = write_fake_mnist(tmp_path / "raw")
    use_layout(monkeypatch, layout)
    return tmp_path / "raw", layout


# --- the fixed facts -----------------------------------------------------------------


def test_config_constants_match_the_mnist_layout():
    layout = mnist.MNIST_LAYOUT
    assert MNIST_NUM_SAMPLES == layout.num_samples == 70000
    assert MNIST_NUM_FEATURES == math.prod(mnist.IMAGE_SHAPE) == 784
    assert MNIST_NUM_CLASSES == mnist.NUM_CLASSES == 10
    assert MNIST_SPLIT_FRACTIONS == layout.split_fractions
    assert layout.split_sizes == (55000, 5000, 10000)


def test_published_md5_checksums_are_recorded_for_every_file():
    assert [f.md5 for f in mnist.MNIST_LAYOUT.files] == [
        "f68b3c2dcbeaaa9fbdd348bbdeb94873", "d53e105ee54ea40749a09fcbcd1e9432",
        "9fb629c4189551a2d022fa330f9573f3", "ec29112dd5afa0611ce80d1b7f02629c"]


# --- files -----------------------------------------------------------------------------


def test_missing_directory_is_reported_without_its_path(tmp_path):
    with pytest.raises(DataError, match="does not exist") as error:
        mnist.verify_files(tmp_path / "nowhere")
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize("damage", ["missing", "truncated", "flipped"])
def test_damaged_files_are_rejected_by_name(fake, damage):
    directory, layout = fake
    path = directory / layout.test_labels.name
    data = bytearray(path.read_bytes())
    if damage == "missing":
        path.unlink()
        expected = "is missing"
    elif damage == "truncated":
        path.write_bytes(data[:-1])
        expected = "bytes, expected"
    else:
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        expected = "SHA-256"
    with pytest.raises(DataError, match=expected) as error:
        mnist.load_raw(directory)
    assert layout.test_labels.name in str(error.value)
    assert str(directory) not in str(error.value)


def test_load_raw_returns_read_only_arrays_in_official_order(fake):
    directory, _ = fake
    images, labels = mnist.load_raw(directory)
    assert images.shape == (TRAIN + TEST, 28, 28) and images.dtype == np.uint8
    assert labels.shape == (TRAIN + TEST,) and labels.dtype == np.int64
    assert not images.flags.writeable and not labels.flags.writeable


def test_labels_outside_0_to_9_are_rejected_even_with_valid_checksums(tmp_path, monkeypatch):
    from mnist_fixture import fake_arrays

    _, labels = fake_arrays()
    labels = labels.copy()
    labels[3] = 10
    use_layout(monkeypatch, write_fake_mnist(tmp_path, labels_override=labels))
    with pytest.raises(DataError, match="labels must lie in"):
        mnist.load_raw(tmp_path)


# --- IDX parsing ----------------------------------------------------------------------


GOOD = idx_bytes(np.zeros((2, 28, 28), np.uint8))


@pytest.mark.parametrize("data, message", [
    (b"\x00\x00", "too short"),
    (b"\x01" + GOOD[1:], "not an unsigned-byte"),
    (GOOD[:2] + b"\x0d" + GOOD[3:], "not an unsigned-byte"),
    (idx_bytes(np.zeros((2, 784), np.uint8)), "expected 3 dimensions"),
    (idx_bytes(np.zeros((3, 28, 28), np.uint8)), "expected shape"),
    (idx_bytes(np.zeros((2, 28, 27), np.uint8)), "expected shape"),
    (GOOD[:-1], "bytes, got"),
    (GOOD + b"\x00", "bytes, got"),
])
def test_malformed_idx_data_is_rejected(data, message):
    with pytest.raises(DataError, match=message):
        mnist.read_idx(data, ndim=3, count=2, dims=(28, 28))


def test_decompressed_data_larger_than_expected_is_rejected(fake):
    directory, layout = fake
    with pytest.raises(DataError, match="larger than expected"):
        mnist._read_gzip(directory / layout.train_images.name, 100)


def test_idx_values_round_trip(fake):
    directory, layout = fake
    raw = gzip.decompress((directory / layout.train_labels.name).read_bytes())
    labels = mnist.read_idx(raw, ndim=1, count=TRAIN)
    assert np.array_equal(labels, np.frombuffer(raw, np.uint8, offset=8))


# --- split ---------------------------------------------------------------------------


def test_val_split_is_stratified_by_largest_remainder():
    labels = np.repeat(np.arange(10), [10] * 9 + [110])  # N = 200
    train, val = mnist.stratified_val_indices(labels, 26, np.random.default_rng(0))
    # quotas 1.3 (classes 0-8) and 14.3 (class 9): floors sum to 23; the 3 left over
    # go to the equal remainders 0.3, smaller class first
    assert np.bincount(labels[val], minlength=10).tolist() == [2, 2, 2, 1, 1, 1, 1, 1, 1, 14]
    assert np.intersect1d(train, val).size == 0 and train.size + val.size == 200


def test_val_split_needs_every_class_in_both_parts():
    labels = np.repeat(np.arange(10), [5, 5, 5, 5, 5, 5, 5, 5, 5, 55])
    with pytest.raises(DataError, match="every class must be in both"):
        mnist.stratified_val_indices(labels, 13, np.random.default_rng(0))


def test_val_split_partitions_the_training_rows_proportionally():
    labels = np.random.default_rng(1).choice(10, 5000, p=np.arange(1, 11) / 55)
    train, val = mnist.stratified_val_indices(labels, 500, np.random.default_rng(2))
    assert val.size == 500 and train.size == 4500
    assert np.array_equal(np.sort(np.concatenate([train, val])), np.arange(5000))
    expected = np.bincount(labels, minlength=10) * 500 / 5000
    assert np.abs(np.bincount(labels[val], minlength=10) - expected).max() < 1


def test_val_split_depends_only_on_the_generator():
    labels = np.random.default_rng(1).choice(10, 1000)
    a = mnist.stratified_val_indices(labels, 100, np.random.default_rng(5))
    b = mnist.stratified_val_indices(labels, 100, np.random.default_rng(5))
    c = mnist.stratified_val_indices(labels, 100, np.random.default_rng(6))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[1], c[1])


# --- normalization and preprocessing ----------------------------------------------------


def test_normalization_statistics_are_exact():
    images = np.random.default_rng(3).integers(0, 256, (50, 28, 28), dtype=np.uint8)
    mean, std = mnist.fit_normalization(images)
    values = [Fraction(int(v), 255) for v in images.reshape(-1)]
    exact_mean = sum(values) / len(values)
    exact_var = sum((v - exact_mean) ** 2 for v in values) / len(values)
    assert mean == float(exact_mean)
    assert abs(std - math.sqrt(exact_var)) <= math.ulp(std)


def test_constant_images_are_rejected():
    with pytest.raises(DataError, match="no pixel variance"):
        mnist.fit_normalization(np.full((3, 28, 28), 7, np.uint8))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_preprocessing_matches_the_inference_steps_bit_for_bit(dtype):
    images = np.random.default_rng(4).integers(0, 256, (20, 28, 28), dtype=np.uint8)
    steps = mnist.preprocessing_steps(0.13, 0.31, dtype)
    x = images
    for step in (Flatten(), ToFloat(dtype, mnist.PIXEL_SCALE), Normalize(0.13, 0.31)):
        x = step.apply(x)
    result = mnist.preprocess(images, steps)
    assert result.dtype == np.dtype(dtype) and np.array_equal(result, x)


# --- dataset -------------------------------------------------------------------------


def test_mnist_dataset_from_fake_files(fake):
    directory, layout = fake
    dataset = build(mnist_config(), directory)
    assert [len(s) for _, s in dataset.splits()] == [TRAIN - VAL, VAL, TEST]
    assert np.array_equal(dataset.test.indices, np.arange(TRAIN, TRAIN + TEST))
    assert dataset.train.indices.max() < TRAIN and dataset.val.indices.max() < TRAIN
    assert dataset.num_features == 784 and dataset.train.X.dtype == np.float32
    images, labels = mnist.load_raw(directory)
    for _, split in dataset.splits():
        assert np.array_equal(split.y, labels[split.indices])
    provenance = dataset.provenance
    assert provenance["split"] == {"algorithm": mnist.SPLIT_ALGORITHM,
                                   "sizes": [TRAIN - VAL, VAL, TEST]}
    assert [f["sha256"] for f in provenance["source"]["files"]] == [f.sha256 for f in layout.files]
    mean, std = mnist.fit_normalization(images[dataset.train.indices])
    assert provenance["normalization"] == {"fitted_on": "train", "mean": mean, "std": std}
    assert provenance["preprocessing"] == mnist.preprocessing_steps(mean, std, "float32")
    assert set(provenance["random"]["streams"]) == {"split"}
    assert str(directory) not in dataset.provenance_json


def test_normalization_uses_the_train_split_only(fake):
    directory, _ = fake
    dataset = build(mnist_config(), directory)
    images, _ = mnist.load_raw(directory)
    everything = mnist.fit_normalization(images)
    assert dataset.provenance["normalization"]["mean"] != everything[0]
    assert abs(float(dataset.train.X.astype(np.float64).mean())) < 1e-6


def test_mnist_dataset_is_deterministic_and_follows_data_seed_only(fake):
    directory, _ = fake
    a = build(mnist_config(seed=1, data_seed=9), directory)
    b = build(mnist_config(seed=2, data_seed=9), directory)
    c = build(mnist_config(seed=1, data_seed=10), directory)
    assert a.fingerprint == b.fingerprint != c.fingerprint
    assert np.array_equal(a.test.indices, c.test.indices)  # X differs: statistics follow train


def test_float64_mnist(fake):
    directory, _ = fake
    dataset = build(mnist_config(dtype="float64"), directory)
    assert dataset.train.X.dtype == np.float64
    assert dataset.provenance["preprocessing"][1]["dtype"] == "float64"


def test_build_dataset_reports_missing_files(tmp_path):
    with pytest.raises(DataError, match="does not exist"):
        build(mnist_config(), tmp_path / "absent")


def test_raw_image_is_the_source_row(fake):
    directory, _ = fake
    images, _ = mnist.load_raw(directory)
    assert np.array_equal(mnist.raw_image(directory, 250), images[250:251])


# --- configuration -----------------------------------------------------------------------


def test_mnist_config_resolves_the_fixed_values():
    data = mnist_config().data
    assert (data.num_samples, data.num_features, data.num_classes) == (70000, 784, 10)
    assert data.split_fractions == MNIST_SPLIT_FRACTIONS and data.noise is None
    assert DataConfig(kind="mnist", num_classes=10) == DataConfig(kind="mnist")


@pytest.mark.parametrize("key, value, message", [
    ("num_samples", 60000, "fixed for mnist"), ("num_features", 28, "fixed for mnist"),
    ("split_fractions", [0.8, 0.1, 0.1], "fixed for mnist"),
    ("noise", 0.0, "not used by mnist"), ("separation", 1.0, "not used by mnist"),
])
def test_mnist_config_rejects_other_values_of_fixed_settings(key, value, message):
    with pytest.raises(Exception, match=message):
        DataConfig(kind="mnist", **{key: value})


def test_mnist_config_accepts_the_fixed_values_given_explicitly():
    explicit = DataConfig(kind="mnist", num_samples=70000, num_features=784,
                          split_fractions=list(MNIST_SPLIT_FRACTIONS))
    assert explicit == DataConfig(kind="mnist")


def test_mnist_config_rejects_other_class_counts():
    with pytest.raises(Exception, match="fixed for mnist"):
        DataConfig(kind="mnist", num_classes=9)


def test_mnist_model_must_fit_784_inputs():
    with pytest.raises(Exception, match=r"layer_sizes\[0\] \(10\) must equal data.num_features"):
        RunConfig.from_dict({**mnist_config().to_dict(), "model": {"layer_sizes": [10, 10]}})


def test_mnist_config_round_trips_through_json():
    config = mnist_config()
    assert RunConfig.from_json(config.to_json()) == config
    assert RunConfig.from_json(config.to_json()).config_hash() == config.config_hash()


# --- the real files (skipped unless downloaded) --------------------------------------------

real = pytest.mark.skipif(not REAL_DATA_DIR.is_dir(), reason="MNIST files not downloaded")


@real
def test_real_mnist_files_verify_and_split():
    dataset = build(mnist_config(), REAL_DATA_DIR)
    assert [len(s) for _, s in dataset.splits()] == [55000, 5000, 10000]
    assert np.bincount(dataset.test.y).tolist() == [980, 1135, 1032, 1010, 982, 892, 958,
                                                    1028, 974, 1009]
    train_and_val = np.bincount(dataset.train.y) + np.bincount(dataset.val.y)
    assert train_and_val.tolist() == [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851,
                                      5949]
    norm = dataset.provenance["normalization"]
    assert abs(norm["mean"] - 0.1307) < 1e-3 and abs(norm["std"] - 0.3081) < 1e-3
    assert build(mnist_config(), REAL_DATA_DIR).fingerprint == dataset.fingerprint


@real
def test_real_mnist_sample_traces_from_raw_pixels_and_verifies():
    from nnlab.backends.numpy_reference import ReferenceEngine
    from nnlab.inference import InferenceSession, dataset_input, snapshot_from_params, verify_trace
    from nnlab.numpy_nn.model import MLP

    config = mnist_config()
    model = snapshot_from_params(dict(MLP((784, 16, 10), rng=0).params), provenance={})
    given = dataset_input(config, "test", 0, data_dir=REAL_DATA_DIR)
    trace = InferenceSession(ReferenceEngine(model), preprocessing=given.preprocessing,
                             retain=0).run(given.sample)
    assert trace.values("input").shape == (1, 28, 28) and given.sample.label == 7
    assert verify_trace(trace, model).passed
    dataset = build(config, REAL_DATA_DIR)
    assert np.array_equal(trace.values("a0")[0], dataset.test.X[0])
