"""MNIST: verified files, strict IDX reading, the fixed split and recorded preprocessing.

Files. The four gzip files of the original distribution, checked by size and
SHA-256 before use (MNIST_FILES). Nothing here downloads; `nnlab.fetch_mnist` does,
when its user runs it. File contents are trusted only after the checksum matches,
and the IDX parser still checks every header field and the exact length.

Rows. The official 60 000 training images are source rows 0..59 999 and the
official 10 000 test images are rows 60 000..69 999 (`indices` in each Split).

Split, algorithm SPLIT_ALGORITHM:
- test = the official test set, in its original order;
- val = VAL_SIZE rows of the official training set, stratified: class c gets
  floor(VAL_SIZE * n_c / N) rows, and the rows left over go to the classes with
  the largest remainders (ties: smaller class first); within a class the rows
  are chosen by a random permutation from the "split" stream;
- train = the other training rows; train and val are each in random order.

Preprocessing, the same three steps the inference trace records as stages:
flatten (N, 28, 28) -> (N, 784); to_float (cast to dtype, multiply by 1/255);
normalize ((x - mean) / std, scalar statistics). mean and std are fitted on the
train split only, exactly: from integer sums of the uint8 pixels, as rational
numbers rounded once to float64. The arithmetic below matches
`nnlab.inference.inputs` bit for bit (tested).
"""

import dataclasses
import gzip
import hashlib
import math
import struct
from collections.abc import Mapping
from fractions import Fraction
from os import PathLike
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from nnlab.data.synthetic import DataError

SOURCE_NAME: Final = "mnist"
# Raise when anything below changes the data a configuration produces.
PIPELINE_VERSION: Final = 1
SPLIT_ALGORITHM: Final = "mnist-official-test-stratified-val-v1"
IMAGE_SHAPE: Final = (28, 28)
NUM_CLASSES: Final = 10
PIXEL_SCALE: Final = 1.0 / 255.0
DEFAULT_DATA_DIR: Final = Path("data") / "mnist" / "raw"


@dataclasses.dataclass(frozen=True)
class FileSpec:
    name: str
    sha256: str
    md5: str  # the checksum published with the mirror; informational
    size: int  # gzip file size in bytes


@dataclasses.dataclass(frozen=True)
class Layout:
    """Expected files and counts. MNIST_LAYOUT is the real one; tests use small ones."""

    train_images: FileSpec
    train_labels: FileSpec
    test_images: FileSpec
    test_labels: FileSpec
    train_count: int
    test_count: int
    val_size: int

    @property
    def files(self) -> tuple[FileSpec, ...]:
        return (self.train_images, self.train_labels, self.test_images, self.test_labels)

    @property
    def num_samples(self) -> int:
        return self.train_count + self.test_count

    @property
    def split_sizes(self) -> tuple[int, int, int]:
        return (self.train_count - self.val_size, self.val_size, self.test_count)

    @property
    def split_fractions(self) -> tuple[float, float, float]:
        return tuple(size / self.num_samples for size in self.split_sizes)


MNIST_LAYOUT: Final = Layout(
    train_images=FileSpec(
        "train-images-idx3-ubyte.gz",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873", 9912422),
    train_labels=FileSpec(
        "train-labels-idx1-ubyte.gz",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "d53e105ee54ea40749a09fcbcd1e9432", 28881),
    test_images=FileSpec(
        "t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "9fb629c4189551a2d022fa330f9573f3", 1648877),
    test_labels=FileSpec(
        "t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        "ec29112dd5afa0611ce80d1b7f02629c", 4542),
    train_count=60000,
    test_count=10000,
    val_size=5000,
)


# --- files ------------------------------------------------------------------------


def verify_files(data_dir: str | PathLike[str], layout: Layout | None = None) -> None:
    """Every file present with the expected size and SHA-256. Messages name files, not paths."""
    layout = layout or MNIST_LAYOUT
    root = Path(data_dir)
    if not root.is_dir():
        raise DataError("the MNIST data directory does not exist; run `python -m "
                        "nnlab.fetch_mnist` or pass the directory that holds the files")
    for spec in layout.files:
        path = root / spec.name
        if not path.is_file():
            raise DataError(f"MNIST file {spec.name} is missing; run `python -m nnlab.fetch_mnist`")
        size = path.stat().st_size
        if size != spec.size:
            raise DataError(f"MNIST file {spec.name} has {size} bytes, expected {spec.size}")
        if file_sha256(path) != spec.sha256:
            raise DataError(f"MNIST file {spec.name} does not match its SHA-256 checksum")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_idx(data: bytes, *, ndim: int, count: int, dims: tuple[int, ...] = (),
             what: str = "IDX data") -> NDArray[np.uint8]:
    """Strict IDX reader for unsigned-byte arrays: header, shape and exact length."""
    if len(data) < 4 + 4 * ndim:
        raise DataError(f"{what}: too short for an IDX header")
    zero, type_code, rank = struct.unpack(">HBB", data[:4])
    if zero != 0 or type_code != 0x08:
        raise DataError(f"{what}: not an unsigned-byte IDX file")
    if rank != ndim:
        raise DataError(f"{what}: expected {ndim} dimensions, got {rank}")
    shape = struct.unpack(f">{ndim}I", data[4:4 + 4 * ndim])
    if shape != (count, *dims):
        raise DataError(f"{what}: expected shape {(count, *dims)}, got {shape}")
    header = 4 + 4 * ndim
    if len(data) != header + math.prod(shape):
        raise DataError(f"{what}: expected {header + math.prod(shape)} bytes, got {len(data)}")
    array = np.frombuffer(data, dtype=np.uint8, offset=header).reshape(shape)
    return array


def _read_gzip(path: Path, limit: int) -> bytes:
    with gzip.open(path, "rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise DataError(f"{path.name}: decompressed data is larger than expected")
    return data


def load_raw(data_dir: str | PathLike[str], layout: Layout | None = None
             ) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Verified images (N, 28, 28) uint8 and labels (N,) int64; train rows first, then test."""
    layout = layout or MNIST_LAYOUT
    verify_files(data_dir, layout)
    root = Path(data_dir)
    parts = []
    for images, labels, count in ((layout.train_images, layout.train_labels, layout.train_count),
                                  (layout.test_images, layout.test_labels, layout.test_count)):
        pixels = math.prod(IMAGE_SHAPE)
        x = read_idx(_read_gzip(root / images.name, 16 + count * pixels), ndim=3, count=count,
                     dims=IMAGE_SHAPE, what=images.name)
        y = read_idx(_read_gzip(root / labels.name, 8 + count), ndim=1, count=count,
                     what=labels.name)
        if y.max() >= NUM_CLASSES:
            raise DataError(f"{labels.name}: labels must lie in [0, {NUM_CLASSES - 1}]")
        parts.append((x, y.astype(np.int64)))
    images = np.concatenate([parts[0][0], parts[1][0]])
    labels = np.concatenate([parts[0][1], parts[1][1]])
    images.flags.writeable = False
    labels.flags.writeable = False
    return images, labels


# --- split ------------------------------------------------------------------------


def stratified_val_indices(labels: NDArray[np.int64], val_size: int,
                           rng: np.random.Generator) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """(train, val) indices into `labels`, val stratified by class (module docstring)."""
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    if counts.min() == 0:
        raise DataError("every class must occur in the training images")
    n = labels.size
    if not 0 < val_size < n:
        raise DataError(f"val_size must be in (0, {n}), got {val_size}")
    quotas = [Fraction(val_size * int(c), n) for c in counts]
    take = [math.floor(q) for q in quotas]
    by_remainder = sorted(range(NUM_CLASSES), key=lambda c: (take[c] - quotas[c], c))
    for c in by_remainder[: val_size - sum(take)]:
        take[c] += 1
    if any(t == 0 or t == c for t, c in zip(take, counts)):
        raise DataError("every class must be in both the train and the val split")
    train, val = [], []
    for c in range(NUM_CLASSES):
        members = rng.permutation(np.flatnonzero(labels == c))
        val.append(members[: take[c]])
        train.append(members[take[c]:])
    return (rng.permutation(np.concatenate(train)).astype(np.int64),
            rng.permutation(np.concatenate(val)).astype(np.int64))


# --- preprocessing ----------------------------------------------------------------


def fit_normalization(images: NDArray[np.uint8]) -> tuple[float, float]:
    """Exact mean and (population) standard deviation of images / 255."""
    values = images.reshape(-1).astype(np.int64)
    m = values.size
    s1 = int(values.sum())
    s2 = int((values * values).sum())
    mean = Fraction(s1, m * 255)
    variance = Fraction(s2 * m - s1 * s1, m * m * 255 * 255)
    if variance <= 0:
        raise DataError("the training images have no pixel variance")
    # sqrt of a rational: float64 rounding of an exact value via integer square root.
    scale = 1 << 128
    std = math.isqrt(variance.numerator * scale * scale // variance.denominator) / scale
    return float(mean), float(std)


def preprocessing_steps(mean: float, std: float, dtype: str) -> list[dict[str, Any]]:
    """The JSON description `nnlab.inference` turns into trace stages."""
    return [
        {"name": "flatten"},
        {"name": "to_float", "dtype": dtype, "scale": PIXEL_SCALE},
        {"name": "normalize", "mean": mean, "std": std},
    ]


def preprocess(images: NDArray[np.uint8], steps: list[Mapping[str, Any]]) -> NDArray[np.floating]:
    """Apply the described steps; same operations, order and dtypes as nnlab.inference."""
    x: np.ndarray = images
    for step in steps:
        if step["name"] == "flatten":
            x = x.reshape(x.shape[0], -1)
        elif step["name"] == "to_float":
            dtype = np.dtype(step["dtype"])
            x = x.astype(dtype) * dtype.type(step["scale"])
        elif step["name"] == "normalize":
            t = x.dtype.type
            x = (x - t(step["mean"])) / t(step["std"])
        else:
            raise DataError(f"unknown preprocessing step {step['name']!r}")
    return x


# --- dataset ----------------------------------------------------------------------


def build_mnist_dataset(spec: Any, streams: Any, data_dir: str | PathLike[str] | None,
                        layout: Layout | None = None):
    """The MNIST Dataset: verified files, the fixed split and fitted normalization.

    `layout` defaults to MNIST_LAYOUT, looked up at call time (tests substitute it).
    """
    layout = layout or MNIST_LAYOUT
    from nnlab.data.dataset import Dataset, Split, canonical_json

    images, labels = load_raw(DEFAULT_DATA_DIR if data_dir is None else data_dir, layout)
    train_rows, val_rows = stratified_val_indices(labels[: layout.train_count], layout.val_size,
                                                  streams.split())
    test_rows = np.arange(layout.train_count, layout.num_samples, dtype=np.int64)
    mean, std = fit_normalization(images[train_rows])
    steps = preprocessing_steps(mean, std, spec.dtype)
    splits = [Split(preprocess(images[rows], steps), labels[rows], rows)
              for rows in (train_rows, val_rows, test_rows)]

    random = streams.describe()
    provenance = {
        "data": {"kind": SOURCE_NAME, "num_classes": NUM_CLASSES, "dtype": spec.dtype,
                 "split_fractions": list(layout.split_fractions)},
        "source": {
            "name": SOURCE_NAME,
            "files": [{"name": f.name, "sha256": f.sha256, "size": f.size} for f in layout.files],
            "image_shape": list(IMAGE_SHAPE),
            "rows": {"train": [0, layout.train_count],
                     "test": [layout.train_count, layout.num_samples]},
        },
        "split": {"algorithm": SPLIT_ALGORITHM, "sizes": [len(s) for s in splits]},
        "preprocessing": steps,
        "normalization": {"fitted_on": "train", "mean": mean, "std": std},
        "random": {
            "scheme": random["scheme"],
            "bit_generator": random["bit_generator"],
            "namespace": random["namespace"],
            "data_seed": random["data_seed"],
            "streams": {"split": dict(random["streams"]["split"])},
        },
    }
    return Dataset(train=splits[0], val=splits[1], test=splits[2], num_classes=NUM_CLASSES,
                   split_fractions=layout.split_fractions,
                   provenance_json=canonical_json(provenance))


def raw_image(data_dir: str | PathLike[str] | None, source_row: int,
              layout: Layout | None = None) -> NDArray[np.uint8]:
    """The raw (1, 28, 28) uint8 image of one source row, from verified files."""
    layout = layout or MNIST_LAYOUT
    images, _ = load_raw(DEFAULT_DATA_DIR if data_dir is None else data_dir, layout)
    return images[source_row:source_row + 1]
