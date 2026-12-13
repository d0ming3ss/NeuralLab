"""Run configuration: frozen dataclasses, strict JSON loading and stable hashes.

A configuration is validated completely when it is constructed, whether from
JSON or directly in Python, and normalized so that equal settings compare and
hash equal: lists become tuples, integers in float fields become floats, and
an omitted `data_seed` becomes `seed`.

JSON loading is strict: unknown keys, duplicate keys, missing required keys,
NaN/Infinity literals and wrong types are all errors (`ConfigError`).

Hashes are SHA-256 over canonical JSON (sorted keys, no whitespace, ASCII):
- `config_hash` covers the whole configuration.
- `trajectory_hash` leaves out settings that cannot change the numbers a run
  computes (see TRAJECTORY_EXCLUDED); resuming requires it to match.
Adding or renaming a field changes both hashes. That is intended: it marks
older checkpoints as belonging to a different configuration schema.
"""

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from os import PathLike
from typing import Any, ClassVar, Final, Literal

from nnlab.training.errors import ConfigError

CONFIG_SCHEMA_VERSION: Final = 1
# Seeds must also fit a signed 64-bit integer, so other JSON readers (Swift) can hold them.
MAX_SEED: Final = 2**63 - 1

DATA_KINDS: Final = ("gaussian_blobs", "spirals", "mnist")
SYNTHETIC_DEFAULT_SPLIT: Final = (0.7, 0.15, 0.15)
# Fixed by the MNIST pipeline (nnlab.data.mnist.MNIST_LAYOUT; a test keeps them equal).
# Written out here because this package must not import NumPy at import time.
MNIST_NUM_SAMPLES: Final = 70000
MNIST_NUM_FEATURES: Final = 784
MNIST_NUM_CLASSES: Final = 10
MNIST_SPLIT_FRACTIONS: Final = (55000 / 70000, 5000 / 70000, 10000 / 70000)
DTYPES: Final = ("float32", "float64")
OPTIMIZERS: Final = ("sgd", "adam")
MONITORS: Final = ("val_loss", "val_accuracy")
BACKENDS: Final = ("numpy",)
ADAM_DEFAULTS: Final = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}
SPLIT_SUM_TOLERANCE: Final = 1e-9
RUN_NAME_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

# (section, key) pairs left out of the trajectory hash: the epoch budget, how
# often batches are logged, the run's display name and where runs are stored.
TRAJECTORY_EXCLUDED: Final = (
    ("training", "epochs"),
    ("training", "log_every_n_batches"),
    (None, "run_name"),
    ("checkpoint", "root_dir"),
)


# --- value checks ---------------------------------------------------------


def _describe(value: Any) -> str:
    return f"{type(value).__name__} {value!r}"


def _int(value: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    # bool is a subclass of int, but `true` is never a valid count.
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ConfigError(f"{name} must be an integer, got {_describe(value)}")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {value}")
    return value


def _float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    exclusive_maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"{name} must be a number, got {_describe(value)}")
    try:
        value = float(value)
    except OverflowError:
        raise ConfigError(f"{name} is too large to be a float: {value}") from None
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite, got {value}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    if exclusive_minimum is not None and value <= exclusive_minimum:
        raise ConfigError(f"{name} must be > {exclusive_minimum}, got {value}")
    if exclusive_maximum is not None and value >= exclusive_maximum:
        raise ConfigError(f"{name} must be < {exclusive_maximum}, got {value}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false, got {_describe(value)}")
    return value


def _choice(value: Any, name: str, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(f"{name} must be one of {list(choices)}, got {_describe(value)}")
    return value


def _tuple(value: Any, name: str) -> tuple:
    # A string is a sequence too, but never a valid list of numbers.
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{name} must be a list, got {_describe(value)}")
    return tuple(value)


class _Section:
    """Shared helpers. `_SECTION` prefixes error messages, e.g. "training.epochs"."""

    _SECTION: ClassVar[str | None] = None

    def _name(self, field: str) -> str:
        return field if self._SECTION is None else f"{self._SECTION}.{field}"

    def _set(self, field: str, value: Any) -> None:
        object.__setattr__(self, field, value)


# --- sections -------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class DataConfig(_Section):
    """Classification data, split into train, validation and test.

    Synthetic kinds (`gaussian_blobs`, `spirals`) need `num_samples`,
    `num_features`, `num_classes` and `noise`. `separation` scales the distance
    between class centres of `gaussian_blobs` and must be omitted for `spirals`,
    which are two-dimensional. `split_fractions` defaults to (0.7, 0.15, 0.15).

    `mnist` reads the verified MNIST files. Its sizes and split are fixed
    (70 000 samples of 784 pixels, 10 classes; 55 000 / 5 000 / 10 000):
    `num_samples`, `num_features`, `num_classes` and `split_fractions` may be
    omitted or given with exactly those values, and after construction hold them;
    `noise` and `separation` must be omitted. Only `dtype` is a choice.
    """

    _SECTION: ClassVar[str] = "data"

    kind: Literal["gaussian_blobs", "spirals", "mnist"]
    num_samples: int | None = None
    num_features: int | None = None
    num_classes: int | None = None
    noise: float | None = None
    separation: float | None = None
    split_fractions: tuple[float, float, float] | None = None
    dtype: Literal["float32", "float64"] = "float32"

    def __post_init__(self) -> None:
        n = self._name
        self._set("kind", _choice(self.kind, n("kind"), DATA_KINDS))
        self._set("dtype", _choice(self.dtype, n("dtype"), DTYPES))
        if self.kind == "mnist":
            self._post_init_mnist()
            return

        missing = [key for key in ("num_samples", "num_features", "num_classes", "noise")
                   if getattr(self, key) is None]
        if missing:
            raise ConfigError(f"data: missing required key(s) {missing} for {self.kind}")
        if self.split_fractions is None:
            self._set("split_fractions", SYNTHETIC_DEFAULT_SPLIT)
        self._set("num_classes", _int(self.num_classes, n("num_classes"), minimum=2))
        self._set("num_features", _int(self.num_features, n("num_features"), minimum=1))
        self._set(
            "num_samples", _int(self.num_samples, n("num_samples"), minimum=self.num_classes)
        )
        self._set("noise", _float(self.noise, n("noise"), minimum=0.0))

        if self.kind == "gaussian_blobs":
            if self.separation is None:
                raise ConfigError(f"{n('separation')} is required for gaussian_blobs")
            self._set(
                "separation", _float(self.separation, n("separation"), exclusive_minimum=0.0)
            )
        else:
            if self.separation is not None:
                raise ConfigError(f"{n('separation')} is not used by {self.kind}; omit it")
            if self.num_features != 2:
                raise ConfigError(
                    f"{n('num_features')} must be 2 for {self.kind}, got {self.num_features}"
                )

        fractions = _tuple(self.split_fractions, n("split_fractions"))
        if len(fractions) != 3:
            raise ConfigError(
                f"{n('split_fractions')} needs 3 values (train, val, test), got {len(fractions)}"
            )
        fractions = tuple(
            _float(f, f"{n('split_fractions')}[{i}]", exclusive_minimum=0.0)
            for i, f in enumerate(fractions)
        )
        if abs(math.fsum(fractions) - 1.0) > SPLIT_SUM_TOLERANCE:
            raise ConfigError(f"{n('split_fractions')} must sum to 1, got {math.fsum(fractions)}")
        # Necessary for a stratified split with every class in every split. The
        # exact split sizes are decided by the data pipeline, which checks again.
        for split, fraction in zip(("train", "val", "test"), fractions):
            if self.num_samples * fraction < self.num_classes:
                raise ConfigError(
                    f"the {split} split would get about {self.num_samples * fraction:g} samples, "
                    f"fewer than num_classes ({self.num_classes}); increase {n('num_samples')}"
                )
        self._set("split_fractions", fractions)

    def _post_init_mnist(self) -> None:
        # Omitted and equal to the fixed value give the same configuration (as with
        # data_seed), so a saved configuration, which holds the resolved values, loads.
        n = self._name
        for key in ("noise", "separation"):
            if getattr(self, key) is not None:
                raise ConfigError(f"{n(key)} is not used by mnist; omit it")
        fixed = {"num_samples": MNIST_NUM_SAMPLES, "num_features": MNIST_NUM_FEATURES,
                 "num_classes": MNIST_NUM_CLASSES}
        for key, value in fixed.items():
            given = getattr(self, key)
            if given is not None and _int(given, n(key)) != value:
                raise ConfigError(f"{n(key)} is fixed for mnist ({value}); omit it, got {given}")
            self._set(key, value)
        if self.split_fractions is not None:
            given = tuple(_float(f, n("split_fractions")) for f in
                          _tuple(self.split_fractions, n("split_fractions")))
            if given != MNIST_SPLIT_FRACTIONS:
                raise ConfigError(
                    f"{n('split_fractions')} is fixed for mnist (55000/5000/10000); omit it"
                )
        self._set("split_fractions", MNIST_SPLIT_FRACTIONS)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelConfig(_Section):
    """Fully connected ReLU network. `layer_sizes` includes input and output sizes.

    `dtype` is the parameter dtype. It may differ from `data.dtype`: the model
    casts its inputs and rejects values that overflow in the cast.
    """

    _SECTION: ClassVar[str] = "model"

    layer_sizes: tuple[int, ...]
    dtype: Literal["float32", "float64"] = "float32"

    def __post_init__(self) -> None:
        n = self._name
        sizes = _tuple(self.layer_sizes, n("layer_sizes"))
        if len(sizes) < 2:
            raise ConfigError(f"{n('layer_sizes')} needs at least an input and an output size")
        self._set(
            "layer_sizes",
            tuple(_int(s, f"{n('layer_sizes')}[{i}]", minimum=1) for i, s in enumerate(sizes)),
        )
        self._set("dtype", _choice(self.dtype, n("dtype"), DTYPES))


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimizerConfig(_Section):
    """SGD or Adam. The Adam settings must be omitted for SGD; for Adam they default
    to beta1=0.9, beta2=0.999, eps=1e-8 and are stored explicitly once resolved."""

    _SECTION: ClassVar[str] = "optimizer"

    name: Literal["sgd", "adam"]
    learning_rate: float
    beta1: float | None = None
    beta2: float | None = None
    eps: float | None = None

    def __post_init__(self) -> None:
        n = self._name
        self._set("name", _choice(self.name, n("name"), OPTIMIZERS))
        self._set(
            "learning_rate", _float(self.learning_rate, n("learning_rate"), exclusive_minimum=0.0)
        )
        if self.name == "sgd":
            for key in ADAM_DEFAULTS:
                if getattr(self, key) is not None:
                    raise ConfigError(f"{n(key)} is an Adam setting; omit it for sgd")
            return
        for key, default in ADAM_DEFAULTS.items():
            if getattr(self, key) is None:
                self._set(key, default)
        for key in ("beta1", "beta2"):
            self._set(key, _float(getattr(self, key), n(key), minimum=0.0, exclusive_maximum=1.0))
        self._set("eps", _float(self.eps, n("eps"), exclusive_minimum=0.0))


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrainingConfig(_Section):
    """Epoch budget, batching, validation schedule and logging frequency.

    The last epoch is always validated, whatever `validate_every` is.
    """

    _SECTION: ClassVar[str] = "training"

    epochs: int
    batch_size: int
    eval_batch_size: int = 1024
    shuffle: bool = True
    drop_last: bool = False
    validate_every: int = 1
    validate_before_training: bool = True
    log_every_n_batches: int = 1

    def __post_init__(self) -> None:
        n = self._name
        for key in ("epochs", "batch_size", "eval_batch_size", "validate_every",
                    "log_every_n_batches"):
            self._set(key, _int(getattr(self, key), n(key), minimum=1))
        for key in ("shuffle", "drop_last", "validate_before_training"):
            self._set(key, _bool(getattr(self, key), n(key)))


@dataclasses.dataclass(frozen=True, kw_only=True)
class EarlyStoppingConfig(_Section):
    """Validation-based model selection, always active, and optional early stopping.

    Stopping is disabled while `patience` is None. Otherwise training stops after
    `patience` validation rounds without an improvement larger than `min_delta`.
    """

    _SECTION: ClassVar[str] = "early_stopping"

    monitor: Literal["val_loss", "val_accuracy"] = "val_loss"
    patience: int | None = None
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        n = self._name
        self._set("monitor", _choice(self.monitor, n("monitor"), MONITORS))
        if self.patience is not None:
            self._set("patience", _int(self.patience, n("patience"), minimum=1))
        self._set("min_delta", _float(self.min_delta, n("min_delta"), minimum=0.0))

    @property
    def mode(self) -> Literal["min", "max"]:
        """Whether a smaller ("min") or larger ("max") monitored value is better."""
        return "min" if self.monitor == "val_loss" else "max"

    @property
    def enabled(self) -> bool:
        return self.patience is not None


@dataclasses.dataclass(frozen=True, kw_only=True)
class CheckpointConfig(_Section):
    """Where runs are stored and which checkpoints are written."""

    _SECTION: ClassVar[str] = "checkpoint"

    enabled: bool = True
    root_dir: str = "experiments/runs"
    save_latest: bool = True
    save_best: bool = True

    def __post_init__(self) -> None:
        n = self._name
        for key in ("enabled", "save_latest", "save_best"):
            self._set(key, _bool(getattr(self, key), n(key)))
        if not isinstance(self.root_dir, str) or not self.root_dir.strip():
            raise ConfigError(
                f"{n('root_dir')} must be a non-empty string, got {_describe(self.root_dir)}"
            )
        if "\x00" in self.root_dir:
            raise ConfigError(f"{n('root_dir')} must not contain NUL characters")


_SECTIONS: Final[dict[str, type[_Section]]] = {
    "data": DataConfig,
    "model": ModelConfig,
    "optimizer": OptimizerConfig,
    "training": TrainingConfig,
    "early_stopping": EarlyStoppingConfig,
    "checkpoint": CheckpointConfig,
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunConfig(_Section):
    """Complete description of one training run.

    `data_seed` defaults to `seed`. After construction it always holds the
    resolved value, so leaving it out and setting it equal to `seed` give the
    same configuration and the same hashes.
    """

    seed: int
    data: DataConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    training: TrainingConfig
    early_stopping: EarlyStoppingConfig = dataclasses.field(default_factory=EarlyStoppingConfig)
    checkpoint: CheckpointConfig = dataclasses.field(default_factory=CheckpointConfig)
    data_seed: int | None = None
    backend: Literal["numpy"] = "numpy"
    run_name: str | None = None
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        version = _int(self.schema_version, "schema_version")
        if version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(
                f"schema_version {version} is not supported; this version reads "
                f"{CONFIG_SCHEMA_VERSION}"
            )
        self._set("schema_version", version)
        self._set("seed", _int(self.seed, "seed", minimum=0, maximum=MAX_SEED))
        data_seed = self.seed if self.data_seed is None else self.data_seed
        self._set("data_seed", _int(data_seed, "data_seed", minimum=0, maximum=MAX_SEED))
        self._set("backend", _choice(self.backend, "backend", BACKENDS))
        if self.run_name is not None and (
            not isinstance(self.run_name, str) or not RUN_NAME_PATTERN.fullmatch(self.run_name)
        ):
            raise ConfigError(
                "run_name must be 1-64 characters from A-Z, a-z, 0-9, '.', '_', '-', "
                f"starting with a letter or digit, got {_describe(self.run_name)}"
            )
        for key, cls in _SECTIONS.items():
            if not isinstance(getattr(self, key), cls):
                raise ConfigError(
                    f"{key} must be a {cls.__name__}, got {type(getattr(self, key)).__name__}"
                )

        sizes = self.model.layer_sizes
        if sizes[0] != self.data.num_features:
            raise ConfigError(
                f"model.layer_sizes[0] ({sizes[0]}) must equal data.num_features "
                f"({self.data.num_features})"
            )
        if sizes[-1] != self.data.num_classes:
            raise ConfigError(
                f"model.layer_sizes[-1] ({sizes[-1]}) must equal data.num_classes "
                f"({self.data.num_classes})"
            )

    # --- dictionaries and JSON ---

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunConfig":
        """Build from parsed JSON. `schema_version` must be present, so files are versioned."""
        _check_keys(cls, data, "config")
        if "schema_version" not in data:
            raise ConfigError("config: missing required key 'schema_version'")
        values = dict(data)
        for key, section_cls in _SECTIONS.items():
            if key in values:
                _check_keys(section_cls, values[key], key)
                values[key] = section_cls(**values[key])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-compatible dictionary; tuples become lists."""
        return _jsonable(dataclasses.asdict(self))

    @classmethod
    def from_json(cls, text: str | bytes) -> "RunConfig":
        try:
            data = json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                              parse_constant=_reject_constant)
        except json.JSONDecodeError as error:
            raise ConfigError(f"config is not valid JSON: {error}") from None
        return cls.from_dict(data)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Readable JSON in field order. Use `canonical_json` for hashing."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def canonical_json(self) -> str:
        return _canonical(self.to_dict())

    def config_hash(self) -> str:
        return _sha256(self.canonical_json())

    def trajectory_hash(self) -> str:
        data = self.to_dict()
        for section, key in TRAJECTORY_EXCLUDED:
            del (data if section is None else data[section])[key]
        return _sha256(_canonical(data))


def load_config(path: str | PathLike[str]) -> RunConfig:
    """Read and validate a JSON configuration file."""
    with open(path, encoding="utf-8") as file:
        return RunConfig.from_json(file.read())


# --- helpers --------------------------------------------------------------


def _check_keys(cls: type, data: Any, where: str) -> None:
    """Reject anything but a JSON object with known keys and every required key."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where} must be a JSON object, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(repr(k) for k in data if k not in fields)
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(unknown)}; allowed keys: {sorted(fields)}"
        )
    missing = sorted(
        name for name, f in fields.items()
        if name not in data
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    )
    if missing:
        raise ConfigError(f"{where}: missing required key(s) {missing}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"config: duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise ConfigError(f"config: {name} is not allowed; every number must be finite")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def _sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()
