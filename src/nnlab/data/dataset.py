"""Immutable datasets, exact stratified splitting and content fingerprints.

Split sizes (`split_sizes`), largest-remainder method:
1. Each fraction is read as the shortest decimal that gives that float (0.15 is
   exactly 3/20) and the three are normalized to sum to exactly 1.
2. Every split gets floor(N * fraction).
3. The 0 to 2 samples left over go to the largest remainders; ties are broken in
   the order train, val, test.

Stratification (`stratified_split_indices`) requires class sizes that differ by
at most one, which the generators guarantee. A split of size s gets s // C
samples of every class and s % C further samples, one each from consecutive
classes: a pointer cycles through the classes (larger classes first) and carries
over from train to val to test. Hence every split is balanced to within one
sample, every class is used up exactly, and every class is in every split if and
only if every split size is at least C.

Fingerprint, format FINGERPRINT_FORMAT. SHA-256 over a sequence of records, each
an 8-byte little-endian length followed by that many bytes:
1. a header: canonical JSON (sorted keys, no whitespace, ASCII) holding the
   format name, num_classes, split_fractions, provenance and, for each split in
   the order train, val, test, its name, its [start, stop) boundaries in the
   concatenated dataset and the name, dtype and shape of each array;
2. the bytes of each array in the order the header lists them (X, y, indices),
   C order, little-endian.
"""

import dataclasses
import functools
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from os import PathLike
from fractions import Fraction
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from nnlab.data.synthetic import (
    GENERATOR_VERSIONS,
    SPIRAL_MIN_RADIUS,
    SPIRAL_TURNS,
    DataError,
    gaussian_blobs,
    require_float,
    require_int,
    spirals,
)

SPLIT_NAMES: Final = ("train", "val", "test")
SPLIT_ALGORITHM: Final = "stratified-largest-remainder-v1"
FINGERPRINT_FORMAT: Final = "nnlab-dataset-v1"
# Same tolerance as the configuration layer, which this package does not import.
SPLIT_SUM_TOLERANCE: Final = 1e-9


class DataSpec(Protocol):
    """The settings `build_dataset` reads. `nnlab.training.config.DataConfig` fits.

    For kind "mnist" only `kind`, `num_classes` and `dtype` are read.
    """

    kind: str
    num_samples: int
    num_features: int
    num_classes: int
    noise: float | None
    separation: float | None
    split_fractions: tuple[float, float, float]
    dtype: str


class DataStreams(Protocol):
    """The random streams `build_dataset` uses. `nnlab.training.seeding.RandomStreams` fits."""

    def data(self) -> np.random.Generator: ...
    def split(self) -> np.random.Generator: ...
    def describe(self) -> Mapping[str, Any]: ...


# --- splitting ------------------------------------------------------------


def _check_fractions(fractions: Any) -> tuple[float, float, float]:
    if isinstance(fractions, str) or not isinstance(fractions, Sequence) or len(fractions) != 3:
        raise DataError(f"data.split_fractions needs 3 values (train, val, test), got {fractions!r}")
    values = tuple(
        require_float(f, f"data.split_fractions[{i}]") for i, f in enumerate(fractions)
    )
    if min(values) <= 0:
        raise DataError(f"data.split_fractions must all be > 0, got {values}")
    if abs(math.fsum(values) - 1.0) > SPLIT_SUM_TOLERANCE:
        raise DataError(f"data.split_fractions must sum to 1, got {math.fsum(values)}")
    return values


def split_sizes(num_samples: int, fractions: Sequence[float]) -> tuple[int, int, int]:
    """Exact (train, val, test) sizes; they always sum to `num_samples`."""
    num_samples = require_int(num_samples, "data.num_samples", minimum=1)
    exact = [Fraction(repr(f)) for f in _check_fractions(fractions)]
    total = sum(exact)
    quotas = [num_samples * f / total for f in exact]
    sizes = [math.floor(q) for q in quotas]
    by_remainder = sorted(range(3), key=lambda i: (sizes[i] - quotas[i], i))
    for i in by_remainder[: num_samples - sum(sizes)]:
        sizes[i] += 1
    return tuple(sizes)


def _check_int_vector(y: Any, where: str, num_classes: int | None = None) -> NDArray[np.int64]:
    """A non-empty int64 vector of non-negative values, below `num_classes` if given."""
    if type(y) is not np.ndarray or y.dtype != np.int64:
        got = getattr(y, "dtype", type(y).__name__)
        raise DataError(f"{where} must be an int64 numpy array, got {got}")
    if y.ndim != 1 or y.size == 0:
        raise DataError(f"{where} must have shape (N,) with N >= 1, got {y.shape}")
    if num_classes is None:
        if y.min() < 0:
            raise DataError(f"{where} must be non-negative")
    elif y.min() < 0 or y.max() >= num_classes:
        raise DataError(f"{where} must lie in [0, {num_classes - 1}]")
    return y


def stratified_split_indices(
    y: NDArray[np.int64],
    *,
    num_classes: int,
    fractions: Sequence[float],
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Partition `range(len(y))` into (train, val, test) indices, each in random order."""
    num_classes = require_int(num_classes, "data.num_classes", minimum=2)
    y = _check_int_vector(y, "y", num_classes)
    if not isinstance(rng, np.random.Generator):
        raise DataError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    counts = np.bincount(y, minlength=num_classes)
    if counts.max() - counts.min() > 1:
        raise DataError(f"class sizes must differ by at most one, got {counts.tolist()}")

    sizes = split_sizes(y.size, fractions)
    for name, size in zip(SPLIT_NAMES, sizes):
        if size < num_classes:
            raise DataError(
                f"data.split_fractions: the {name} split gets {size} of {y.size} samples, fewer "
                f"than data.num_classes ({num_classes}); increase data.num_samples or that fraction"
            )

    # table[c, j]: how many samples of class c go to split j (see the module docstring).
    table = np.empty((num_classes, 3), dtype=np.int64)
    class_order = np.argsort(-counts, kind="stable")
    pointer = 0
    for j, size in enumerate(sizes):
        base, extra = divmod(size, num_classes)
        table[:, j] = base
        table[class_order[(pointer + np.arange(extra)) % num_classes], j] += 1
        pointer = (pointer + extra) % num_classes

    parts: list[list[np.ndarray]] = [[], [], []]
    for c in range(num_classes):
        members = rng.permutation(np.flatnonzero(y == c))
        for part, chunk in zip(parts, np.split(members, np.cumsum(table[c])[:2])):
            part.append(chunk)
    return tuple(rng.permutation(np.concatenate(part)).astype(np.int64) for part in parts)


# --- containers -----------------------------------------------------------


def _frozen_copy(array: np.ndarray) -> np.ndarray:
    """A copy backed by immutable bytes: NumPy refuses to make it, or a view of it, writeable."""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclasses.dataclass(frozen=True, eq=False)
class Split:
    """One split: features `X` (N, D), labels `y` (N,) and source row `indices` (N,).

    `indices[i]` is the position of sample i in the generated data, so overlap
    between splits can be checked. The arrays are read-only private copies.
    """

    X: NDArray[np.floating]
    y: NDArray[np.int64]
    indices: NDArray[np.int64]

    def __post_init__(self) -> None:
        X = self.X
        if type(X) is not np.ndarray or X.dtype not in (np.float32, np.float64):
            got = getattr(X, "dtype", type(X).__name__)
            raise DataError(f"X must be a float32 or float64 numpy array, got {got}")
        if X.ndim != 2 or 0 in X.shape:
            raise DataError(f"X must have shape (N, D) with N, D >= 1, got {X.shape}")
        if not np.isfinite(X).all():
            raise DataError("X contains NaN or infinite values")
        for name in ("y", "indices"):
            value = getattr(self, name)
            _check_int_vector(value, name)
            if value.shape != (X.shape[0],):
                raise DataError(f"{name} must have shape ({X.shape[0]},), got {value.shape}")
        if np.unique(self.indices).size != self.indices.size:
            raise DataError("indices contains duplicates")
        for name in ("X", "y", "indices"):
            object.__setattr__(self, name, _frozen_copy(getattr(self, name)))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __reduce__(self):
        # Copying and unpickling go through the constructor, so copies stay read-only.
        return type(self), (self.X, self.y, self.indices)


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class Dataset:
    """Train, validation and test splits with their provenance and fingerprint.

    Construction checks that the splits agree on D and dtype, that every class is
    in every split, that the sizes are those of `split_sizes` and that the splits
    partition the source rows: nothing shared, nothing dropped.

    `provenance_json` records how the data was made; `provenance` returns it as
    a new dictionary. `numpy_version` is for information and not fingerprinted.
    """

    train: Split
    val: Split
    test: Split
    num_classes: int
    split_fractions: tuple[float, float, float]
    provenance_json: str
    numpy_version: str = np.__version__
    fingerprint: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        set_ = functools.partial(object.__setattr__, self)
        set_("num_classes", require_int(self.num_classes, "data.num_classes", minimum=2))
        set_("split_fractions", _check_fractions(self.split_fractions))
        for name, split in self.splits():
            if not isinstance(split, Split):
                raise DataError(f"{name} must be a Split, got {type(split).__name__}")
        for name, split in self.splits():
            if split.X.shape[1] != self.train.X.shape[1] or split.X.dtype != self.train.X.dtype:
                raise DataError(f"{name}.X differs from train.X in feature count or dtype")
            _check_int_vector(split.y, f"{name}.y", self.num_classes)
            missing = np.flatnonzero(np.bincount(split.y, minlength=self.num_classes) == 0)
            if missing.size:
                raise DataError(f"the {name} split has no sample of class(es) {missing.tolist()}")

        actual = tuple(len(split) for _, split in self.splits())
        expected = split_sizes(sum(actual), self.split_fractions)
        if actual != expected:
            raise DataError(f"split sizes (train, val, test) must be {expected}, got {actual}")
        indices = np.concatenate([split.indices for _, split in self.splits()])
        if not np.array_equal(np.sort(indices), np.arange(indices.size)):
            raise DataError("the splits must partition the source rows without overlap or gaps")

        set_("provenance_json", _canonical_provenance(self.provenance_json))
        set_("fingerprint", _fingerprint(self))

    def splits(self) -> tuple[tuple[str, Split], ...]:
        return tuple(zip(SPLIT_NAMES, (self.train, self.val, self.test)))

    @property
    def num_features(self) -> int:
        return self.train.X.shape[1]

    @property
    def num_samples(self) -> int:
        return len(self.train) + len(self.val) + len(self.test)

    @property
    def provenance(self) -> dict[str, Any]:
        return json.loads(self.provenance_json)

    def __reduce__(self):
        values = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.init}
        return functools.partial(type(self), **values), ()


# --- provenance and fingerprint -------------------------------------------


def canonical_json(data: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, ASCII, finite numbers only."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _canonical_provenance(text: Any) -> str:
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        return canonical_json(data)
    except (TypeError, ValueError) as error:
        raise DataError(f"provenance_json must be a JSON object with finite numbers: {error}")


def _fingerprint(dataset: Dataset) -> str:
    """See the module docstring for the format."""
    layout, payloads, start = [], [], 0
    for name, split in dataset.splits():
        arrays = []
        for array_name in ("X", "y", "indices"):
            array = getattr(split, array_name)
            array = array.astype(array.dtype.newbyteorder("<"), copy=False)
            arrays.append({"name": array_name, "dtype": array.dtype.str, "shape": array.shape})
            payloads.append(array.tobytes(order="C"))
        layout.append(
            {"name": name, "start": start, "stop": start + len(split), "arrays": arrays}
        )
        start += len(split)
    header = canonical_json({
        "format": FINGERPRINT_FORMAT,
        "num_classes": dataset.num_classes,
        "split_fractions": dataset.split_fractions,
        "provenance": dataset.provenance,
        "splits": layout,
    }).encode("ascii")

    digest = hashlib.sha256()
    for record in (header, *payloads):
        digest.update(len(record).to_bytes(8, "little"))
        digest.update(record)
    return "sha256:" + digest.hexdigest()


# --- construction ---------------------------------------------------------


def _generate(spec: DataSpec, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    """Samples, labels and the generator's own fixed settings."""
    common = {
        "num_samples": spec.num_samples,
        "num_classes": spec.num_classes,
        "noise": spec.noise,
        "dtype": spec.dtype,
    }
    if spec.kind == "gaussian_blobs":
        if spec.separation is None:
            raise DataError("data.separation is required for gaussian_blobs")
        X, y = gaussian_blobs(
            rng, num_features=spec.num_features, separation=spec.separation, **common
        )
        return X, y, {}
    if spec.kind == "spirals":
        if spec.separation is not None:
            raise DataError("data.separation is not used by spirals; omit it")
        if require_int(spec.num_features, "data.num_features", minimum=1) != 2:
            raise DataError(f"data.num_features must be 2 for spirals, got {spec.num_features}")
        X, y = spirals(rng, **common)
        return X, y, {"turns": SPIRAL_TURNS, "min_radius": SPIRAL_MIN_RADIUS}
    raise DataError(f"data.kind must be one of {sorted(GENERATOR_VERSIONS)}, got {spec.kind!r}")


def pipeline_meta(kind: str) -> tuple[int, str]:
    """(version, split algorithm) of the pipeline that makes data of `kind`.

    Synthetic kinds: the generator version and SPLIT_ALGORITHM. MNIST: the MNIST
    pipeline version and its split algorithm. Recorded in checkpoints.
    """
    if kind == "mnist":
        from nnlab.data import mnist

        return mnist.PIPELINE_VERSION, mnist.SPLIT_ALGORITHM
    if kind not in GENERATOR_VERSIONS:
        raise DataError(f"unknown data kind {kind!r}")
    return GENERATOR_VERSIONS[kind], SPLIT_ALGORITHM


def build_dataset(spec: DataSpec, streams: DataStreams, *,
                  data_dir: "str | PathLike[str] | None" = None) -> Dataset:
    """Generate and split a synthetic dataset, or load and split MNIST.

    Uses only the "data" stream (generation) and the "split" stream (splitting),
    both rooted in `data_seed`, so the training seed has no effect. `data_dir`
    holds the MNIST files (default `data/mnist/raw`); synthetic kinds ignore it.
    """
    if spec.kind == "mnist":
        from nnlab.data.mnist import build_mnist_dataset

        return build_mnist_dataset(spec, streams, data_dir)
    X, y, settings = _generate(spec, streams.data())
    parts = stratified_split_indices(
        y, num_classes=spec.num_classes, fractions=spec.split_fractions, rng=streams.split()
    )
    train, val, test = (Split(X[i], y[i], i) for i in parts)

    # Only what determines the data: the training seed in `describe()` is left out.
    random = streams.describe()
    provenance = {
        "data": {
            "kind": spec.kind,
            "num_samples": int(spec.num_samples),
            "num_features": int(spec.num_features),
            "num_classes": int(spec.num_classes),
            "noise": float(spec.noise),
            "separation": None if spec.separation is None else float(spec.separation),
            "split_fractions": [float(f) for f in spec.split_fractions],
            "dtype": spec.dtype,
        },
        "generator": {"version": GENERATOR_VERSIONS[spec.kind], **settings},
        "split": {"algorithm": SPLIT_ALGORITHM, "sizes": [len(train), len(val), len(test)]},
        "random": {
            "scheme": random["scheme"],
            "bit_generator": random["bit_generator"],
            "namespace": random["namespace"],
            "data_seed": random["data_seed"],
            "streams": {name: dict(random["streams"][name]) for name in ("data", "split")},
        },
    }
    return Dataset(
        train=train,
        val=val,
        test=test,
        num_classes=spec.num_classes,
        split_fractions=spec.split_fractions,
        provenance_json=canonical_json(provenance),
    )
