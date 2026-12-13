"""Named, independent random streams derived from root seeds.

Scheme "seedseq-spawnkey-v1". Every stream is a fresh PCG64 generator seeded with

    SeedSequence(root, spawn_key=(NAMESPACE, stream_id, *path))

| name    | id | root      | path    | used for                       |
|---------|----|-----------|---------|--------------------------------|
| data    | 0  | data_seed | ()      | generating synthetic samples   |
| split   | 1  | data_seed | ()      | splitting into train/val/test  |
| init    | 2  | seed      | ()      | model parameter initialization |
| shuffle | 3  | seed      | (epoch,)| batch order of one epoch       |

Rules:
- Identifiers are permanent. A new stream gets the next unused identifier;
  existing identifiers are never renumbered or reused. Because a stream depends
  only on its own key, adding a stream never changes the existing ones.
- The shuffle generator for an epoch depends only on (seed, epoch), not on
  earlier epochs, so a resumed run shuffles exactly like an uninterrupted one.
- No generator carries state across an epoch boundary, so checkpoints need the
  root seeds and the epoch number, not generator states.
- NAMESPACE keeps these keys apart from `SeedSequence(root).spawn(n)`, whose
  children have the keys (0,), (1,), ..., and from `default_rng(root)`.
- The bit generator is PCG64, chosen explicitly rather than through
  `default_rng`, so a future change of NumPy's default cannot alter streams.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import Any, Final, Protocol

import numpy as np

SEED_SCHEME: Final = "seedseq-spawnkey-v1"
NAMESPACE: Final = 0x6E6E6C62  # ASCII "nnlb"

STREAM_IDS: Final[Mapping[str, int]] = MappingProxyType(
    {"data": 0, "split": 1, "init": 2, "shuffle": 3}
)
# Which root seed each stream derives from: data streams follow `data_seed`, so
# several model seeds can be trained on identical data.
STREAM_ROOTS: Final[Mapping[str, str]] = MappingProxyType(
    {"data": "data_seed", "split": "data_seed", "init": "seed", "shuffle": "seed"}
)


def _non_negative_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{what} must be an integer, got {type(value).__name__} {value!r}")
    if value < 0:
        raise ValueError(f"{what} must be non-negative, got {value}")
    return int(value)


def seed_sequence(root: int, name: str, *path: int) -> np.random.SeedSequence:
    """The SeedSequence of stream `name` under `root`, optionally further keyed by `path`."""
    root = _non_negative_int(root, "root seed")
    if name not in STREAM_IDS:
        raise ValueError(f"unknown random stream {name!r}; known streams: {sorted(STREAM_IDS)}")
    key = tuple(_non_negative_int(p, f"path element of stream {name!r}") for p in path)
    return np.random.SeedSequence(root, spawn_key=(NAMESPACE, STREAM_IDS[name], *key))


def generator(root: int, name: str, *path: int) -> np.random.Generator:
    """A new PCG64 generator at the start of stream `name`. Equal arguments give equal streams."""
    return np.random.Generator(np.random.PCG64(seed_sequence(root, name, *path)))


class _HasSeeds(Protocol):
    seed: int
    data_seed: int


@dataclass(frozen=True)
class RandomStreams:
    """The streams of one run. Every call returns a new generator at the start of its stream."""

    seed: int
    data_seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", _non_negative_int(self.seed, "seed"))
        object.__setattr__(self, "data_seed", _non_negative_int(self.data_seed, "data_seed"))

    @classmethod
    def from_config(cls, config: _HasSeeds) -> "RandomStreams":
        """Use the resolved seeds of a `RunConfig` (`data_seed` already defaults to `seed`)."""
        return cls(seed=config.seed, data_seed=config.data_seed)

    def _root(self, name: str) -> int:
        return getattr(self, STREAM_ROOTS[name])

    def data(self) -> np.random.Generator:
        return generator(self._root("data"), "data")

    def split(self) -> np.random.Generator:
        return generator(self._root("split"), "split")

    def init(self) -> np.random.Generator:
        return generator(self._root("init"), "init")

    def shuffle(self, epoch: int) -> np.random.Generator:
        """Generator for the batch order of `epoch` (1-based), independent of other epochs."""
        epoch = _non_negative_int(epoch, "epoch")
        if epoch < 1:
            raise ValueError(f"epoch is 1-based, got {epoch}")
        return generator(self._root("shuffle"), "shuffle", epoch)

    def describe(self) -> dict[str, Any]:
        """JSON-serializable record of the scheme, for run manifests and checkpoints."""
        return {
            "scheme": SEED_SCHEME,
            "bit_generator": "PCG64",
            "namespace": NAMESPACE,
            "seed": self.seed,
            "data_seed": self.data_seed,
            "streams": {
                name: {"id": stream_id, "root": STREAM_ROOTS[name]}
                for name, stream_id in STREAM_IDS.items()
            },
        }
