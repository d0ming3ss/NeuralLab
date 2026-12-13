"""Inference inputs and recorded preprocessing.

An `InputSample` is the raw input exactly as given (shape (N, ...) with N >= 1)
plus a JSON description of where it came from. Sources never contain paths:
a dataset sample is named by split and index, a file by its SHA-256.

Preprocessing steps are pure array functions with JSON parameters. Each step
becomes a trace stage of its own, so every intermediate image/vector is observed.
"""

import dataclasses
import hashlib
from collections.abc import Mapping
from typing import Any, ClassVar, Protocol

import numpy as np

from nnlab.data import build_dataset
from nnlab.data.dataset import SPLIT_NAMES
from nnlab.inference.trace import DTYPES, freeze
from nnlab.training.config import RunConfig
from nnlab.training.seeding import RandomStreams


class InputError(ValueError):
    """An input or a preprocessing step is invalid."""


@dataclasses.dataclass(frozen=True, eq=False)
class InputSample:
    """`x` is a read-only copy of the raw input; `label` is the true class if known."""

    x: np.ndarray
    source: Mapping[str, Any]
    label: int | None = None

    def __post_init__(self) -> None:
        x = self.x
        if not isinstance(x, np.ndarray) or x.ndim < 2 or x.shape[0] < 1 or 0 in x.shape:
            raise InputError("input must be a numpy array of shape (N, ...) with N >= 1")
        if x.dtype.name not in DTYPES:
            raise InputError(f"unsupported input dtype {x.dtype}")
        copy = np.array(x, copy=True, order="C")
        copy.flags.writeable = False
        object.__setattr__(self, "x", copy)
        source = freeze(dict(self.source), "source")
        if not isinstance(source.get("kind"), str):
            raise InputError("source needs a 'kind'")
        object.__setattr__(self, "source", source)
        if self.label is not None:
            if isinstance(self.label, bool) or not isinstance(self.label, (int, np.integer)):
                raise InputError("label must be an integer or None")
            object.__setattr__(self, "label", int(self.label))


def array_input(x: np.ndarray, *, label: int | None = None, kind: str = "array") -> InputSample:
    """An input given directly (e.g. a drawing): identified by the SHA-256 of its bytes."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return InputSample(x, {"kind": kind, "sha256": digest, "shape": list(x.shape),
                           "dtype": x.dtype.name}, label)


def dataset_sample(config: RunConfig, split: str, index: int, *,
                   expected_fingerprint: str | None = None) -> InputSample:
    """Sample `index` of `split`, regenerated deterministically from the run configuration.

    With `expected_fingerprint` (a model's dataset fingerprint), the regenerated
    dataset must be byte-identical to the one the model was trained on.
    """
    if not isinstance(config, RunConfig):
        raise TypeError(f"config must be a RunConfig, got {type(config).__name__}")
    if split not in SPLIT_NAMES:
        raise InputError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    dataset = build_dataset(config.data, RandomStreams.from_config(config))
    if expected_fingerprint is not None and dataset.fingerprint != expected_fingerprint:
        raise InputError("the regenerated dataset does not match the model's dataset fingerprint")
    part = getattr(dataset, split)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) \
            or not 0 <= index < len(part):
        raise InputError(f"index must be in [0, {len(part)}) for the {split} split, got {index!r}")
    index = int(index)
    return InputSample(part.X[index:index + 1], {
        "kind": "dataset_sample", "split": split, "index": index,
        "source_row": int(part.indices[index]), "dataset_fingerprint": dataset.fingerprint,
    }, int(part.y[index]))


# --- preprocessing ----------------------------------------------------------------


class PreprocessStep(Protocol):
    name: str

    def params(self) -> Mapping[str, Any]: ...

    def apply(self, x: np.ndarray) -> np.ndarray: ...


@dataclasses.dataclass(frozen=True)
class Flatten:
    """(N, d1, d2, ...) -> (N, d1*d2*...), C order (row by row for an image)."""

    name: ClassVar[str] = "flatten"

    def params(self) -> Mapping[str, Any]:
        return {}

    def apply(self, x: np.ndarray) -> np.ndarray:
        return x.reshape(x.shape[0], -1)


@dataclasses.dataclass(frozen=True)
class ToFloat:
    """Cast to float32/float64 and multiply by `scale` (e.g. 1/255 for uint8 pixels)."""

    dtype: str = "float32"
    scale: float = 1.0
    name: ClassVar[str] = "to_float"

    def __post_init__(self) -> None:
        if self.dtype not in ("float32", "float64"):
            raise InputError("ToFloat.dtype must be float32 or float64")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise InputError("ToFloat.scale must be a positive finite number")

    def params(self) -> Mapping[str, Any]:
        return {"dtype": self.dtype, "scale": float(self.scale)}

    def apply(self, x: np.ndarray) -> np.ndarray:
        dtype = np.dtype(self.dtype)
        return x.astype(dtype) * dtype.type(self.scale)


@dataclasses.dataclass(frozen=True)
class Normalize:
    """(x - mean) / std with scalar statistics, in the input's float dtype."""

    mean: float
    std: float
    name: ClassVar[str] = "normalize"

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise InputError("Normalize needs a finite mean and a positive finite std")

    def params(self) -> Mapping[str, Any]:
        return {"mean": float(self.mean), "std": float(self.std)}

    def apply(self, x: np.ndarray) -> np.ndarray:
        if not np.issubdtype(x.dtype, np.floating):
            raise InputError("Normalize needs a floating-point input; add ToFloat first")
        t = x.dtype.type
        return (x - t(self.mean)) / t(self.std)
