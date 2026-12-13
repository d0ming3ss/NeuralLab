"""Helpers for the checkpoint tests. Imported by module name (tests/training has no __init__.py).

`unpack` / `repack` take a checkpoint apart and put it back together with an
implementation independent of `nnlab.training.checkpoint`: hashes are recomputed
here, so a test can corrupt exactly one property and reach the check for it.
"""

import hashlib
import io
import json
import zipfile

import numpy as np
from trainer_fakes import counting_clock, make_dataset, make_sequencer

from nnlab.training.checkpoint import CheckpointWriter
from nnlab.training.events import MemorySink
from nnlab.training.trainer import DatasetSummary, Trainer


def unpack(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            with archive.open(name) as member:
                arrays[name.removesuffix(".npy")] = np.lib.format.read_array(member)
    meta = json.loads(arrays.pop("__meta__").tobytes())
    return meta, arrays


def _canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def rehash(meta: dict, arrays: dict[str, np.ndarray] | None = None) -> dict:
    """Recompute the array index (if arrays are given) and content_sha256."""
    meta = json.loads(json.dumps(meta))
    if arrays is not None:
        meta["arrays"] = {
            name: {"dtype": a.dtype.str, "shape": list(a.shape),
                   "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
            for name, a in arrays.items()
        }
    body = {k: v for k, v in meta.items() if k != "content_sha256"}
    meta["content_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return meta


def repack(meta: dict, arrays: dict[str, np.ndarray], *, rehash_meta: bool = True,
           rehash_arrays: bool = True, meta_bytes: bytes | None = None, compress=False) -> bytes:
    if rehash_meta:
        meta = rehash(meta, arrays if rehash_arrays else None)
    if meta_bytes is None:
        meta_bytes = _canonical(meta)
    buffer = io.BytesIO()
    save = np.savez_compressed if compress else np.savez
    save(buffer, **arrays, __meta__=np.frombuffer(meta_bytes, dtype=np.uint8))
    return buffer.getvalue()


def state_bytes(state) -> dict:
    """Comparable form of a BackendState: name -> (dtype, shape, bytes), plus meta."""
    return {
        "arrays": {k: (v.dtype.str, v.shape, v.tobytes()) for k, v in state.arrays.items()},
        "meta": json.dumps(state.meta, default=dict, sort_keys=True),
    }


def without_durations(history) -> list:
    """History records with wall-clock fields removed, for comparing two runs."""
    def metrics(m):
        if m is None:
            return None
        d = {k: v for k, v in vars(m).items() if k not in ("duration_s", "samples_per_s")}
        return d
    return [(r.epoch, metrics(r.train), metrics(r.val), r.improved, r.best_epoch) for r in history]


def fit(config, backend, run_dir=None, *, sequencer=None, resume_from=None, stop=None,
        extra_sinks=(), memory=None, dataset=None):
    """Run one session. Returns (result, events, trainer)."""
    dataset = make_dataset(config) if dataset is None else dataset
    memory = MemorySink() if memory is None else memory
    writer = None if run_dir is None else CheckpointWriter(run_dir)
    trainer = Trainer(
        config, backend, sequencer=make_sequencer() if sequencer is None else sequencer,
        sinks=(memory, *extra_sinks), stop=stop, clock=counting_clock(), checkpoints=writer,
        resume_from=resume_from,
    )
    result = trainer.fit(dataset.train, dataset.val, DatasetSummary.from_dataset(dataset))
    return result, memory.events, trainer
