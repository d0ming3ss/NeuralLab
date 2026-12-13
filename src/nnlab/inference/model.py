"""Inference models: a trained checkpoint reduced to what inference needs.

`ModelSnapshot` holds the architecture, the read-only parameters and where they
came from. It is built only from a checkpoint that passed `read_checkpoint`'s
full validation; optimizer state is dropped.

model_id = "sha256:" + SHA-256 of the canonical JSON
    {"format": "nnlab-model", "version": 1, "spec": <spec>,
     "arrays": {name: {"dtype", "shape", "sha256" of the little-endian C-order bytes}}}
so it identifies weights + architecture, independent of file names, run ids or
the optimizer, and a trace made elsewhere (e.g. by Core ML in the app) can name
the same model.
"""

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from nnlab.inference.trace import freeze
from nnlab.training.checkpoint import CHECKPOINT_DIR, KINDS, Checkpoint, read_checkpoint
from nnlab.training.config import RunConfig

MODEL_FORMAT: Final = "nnlab-model"
MODEL_VERSION: Final = 1


class ModelError(ValueError):
    """A checkpoint cannot be used as an inference model."""


def _canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _array_digest(array: np.ndarray) -> str:
    little = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return hashlib.sha256(np.ascontiguousarray(little).tobytes()).hexdigest()


def compute_model_id(spec: Mapping[str, Any], params: Mapping[str, np.ndarray]) -> str:
    body = {
        "format": MODEL_FORMAT, "version": MODEL_VERSION, "spec": _plain(spec),
        "arrays": {name: {"dtype": array.dtype.name, "shape": list(array.shape),
                          "sha256": _array_digest(array)} for name, array in params.items()},
    }
    return "sha256:" + hashlib.sha256(_canonical(body)).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def mlp_spec(layer_sizes: tuple[int, ...], dtype: str) -> dict[str, Any]:
    return {
        "architecture": "mlp",
        "layer_sizes": list(layer_sizes),
        "hidden_activation": "relu",
        "output": "logits",
        "dtype": dtype,
        "weight_layout": "in_out",
    }


@dataclasses.dataclass(frozen=True, eq=False)
class ModelSnapshot:
    """An immutable inference model. `params` maps "W1", "b1", ... to read-only arrays."""

    model_id: str
    spec: Mapping[str, Any]
    params: Mapping[str, np.ndarray]
    provenance: Mapping[str, Any]
    source_config: RunConfig | None = None

    @property
    def layer_sizes(self) -> tuple[int, ...]:
        return tuple(self.spec["layer_sizes"])

    @property
    def num_layers(self) -> int:
        return len(self.layer_sizes) - 1

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.spec["dtype"])

    @property
    def num_parameters(self) -> int:
        return sum(int(a.size) for a in self.params.values())

    def describe(self) -> dict[str, Any]:
        """The `model` section of a trace."""
        return {"model_id": self.model_id, "spec": _plain(self.spec),
                "provenance": _plain(self.provenance)}


def snapshot_from_params(params: Mapping[str, np.ndarray], *, provenance: Mapping[str, Any],
                         source_config: RunConfig | None = None) -> ModelSnapshot:
    """A snapshot from W1, b1, ..., WL, bL. Checks the chain of shapes and finiteness."""
    names = sorted(params)
    num_layers = len(params) // 2
    expected = sorted(f"{k}{l}" for l in range(1, num_layers + 1) for k in "Wb")
    if num_layers < 1 or names != expected:
        raise ModelError(f"model parameters must be W1, b1, ..., WL, bL; got {names}")
    dtypes = {np.asarray(a).dtype for a in params.values()}
    if len(dtypes) != 1 or next(iter(dtypes)) not in (np.float32, np.float64):
        raise ModelError(f"model parameters must share dtype float32 or float64, got {dtypes}")
    dtype = next(iter(dtypes))
    sizes: list[int] = []
    frozen = {}
    for layer in range(1, num_layers + 1):
        weight, bias = np.asarray(params[f"W{layer}"]), np.asarray(params[f"b{layer}"])
        if weight.ndim != 2 or bias.shape != (weight.shape[1],):
            raise ModelError(f"layer {layer}: W must be 2-D and b must match its columns")
        if sizes and weight.shape[0] != sizes[-1]:
            raise ModelError(f"layer {layer}: W has {weight.shape[0]} rows, expected {sizes[-1]}")
        if not sizes:
            sizes.append(int(weight.shape[0]))
        sizes.append(int(weight.shape[1]))
        for name, array in ((f"W{layer}", weight), (f"b{layer}", bias)):
            if not np.isfinite(array).all():
                raise ModelError(f"{name} contains NaN or infinity")
            copy = np.array(array, dtype=dtype, copy=True, order="C")
            copy.flags.writeable = False
            frozen[name] = copy
    spec = mlp_spec(tuple(sizes), dtype.name)
    return ModelSnapshot(
        model_id=compute_model_id(spec, frozen),
        spec=freeze(spec, "spec"),
        params=MappingProxyType(frozen),
        provenance=freeze(dict(provenance), "provenance"),
        source_config=source_config,
    )


def snapshot_from_checkpoint(checkpoint: Checkpoint) -> ModelSnapshot:
    """The inference model of a validated checkpoint."""
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError(f"expected a Checkpoint, got {type(checkpoint).__name__}")
    description = checkpoint.backend_description
    if description.get("name") != "numpy":
        raise ModelError(f"unsupported backend {description.get('name')!r} in checkpoint")
    params = {name.removeprefix("model."): array
              for name, array in checkpoint.state.arrays.items() if name.startswith("model.")}
    snapshot = snapshot_from_params(params, provenance={
        "source": "checkpoint",
        "run_id": checkpoint.run_id,
        "checkpoint": checkpoint.kind,
        "epoch": checkpoint.epochs_completed,
        "status": checkpoint.status,
        "trajectory_hash": checkpoint.trajectory_hash,
        "dataset_fingerprint": checkpoint.dataset_fingerprint,
        "dataset_sizes": dict(checkpoint.dataset_sizes),
        "data": checkpoint.config.to_dict()["data"],
    }, source_config=checkpoint.config)
    if list(snapshot.layer_sizes) != list(description.get("layer_sizes", [])):
        raise ModelError("checkpoint arrays do not match the recorded layer sizes")
    if snapshot.dtype.name != description.get("dtype"):
        raise ModelError("checkpoint arrays do not match the recorded dtype")
    return snapshot


def load_model(path: str | PathLike[str], *, kind: str = "best") -> ModelSnapshot:
    """Load from a checkpoint file, or from a run directory (`checkpoints/<kind>.npz`)."""
    path = Path(path)
    if path.is_dir():
        if kind not in KINDS:
            raise ModelError(f"checkpoint kind must be one of {KINDS}, got {kind!r}")
        path = path / CHECKPOINT_DIR / f"{kind}.npz"
    return snapshot_from_checkpoint(read_checkpoint(path))
