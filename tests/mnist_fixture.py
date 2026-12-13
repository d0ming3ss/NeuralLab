"""A small, synthetic stand-in for the MNIST files (same formats, own checksums).

`write_fake_mnist(dir)` writes four gzip IDX files and returns a `Layout` with
their sizes and SHA-256, so the real pipeline (verification, IDX parsing, split,
normalization) runs unchanged on a few hundred images. Tests substitute the
layout with `use_layout(monkeypatch, layout)`.
"""

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np

from nnlab.data import mnist

REAL_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "mnist" / "raw"
TRAIN, TEST, VAL = 230, 60, 40


def idx_bytes(array: np.ndarray, *, type_code: int = 0x08) -> bytes:
    header = struct.pack(">HBB", 0, type_code, array.ndim)
    header += struct.pack(f">{array.ndim}I", *array.shape)
    return header + np.ascontiguousarray(array, dtype=np.uint8).tobytes()


def write_gzip(path: Path, data: bytes) -> mnist.FileSpec:
    path.write_bytes(gzip.compress(data, mtime=0))
    raw = path.read_bytes()
    return mnist.FileSpec(path.name, hashlib.sha256(raw).hexdigest(),
                          hashlib.md5(raw).hexdigest(), len(raw))


def fake_arrays(seed: int = 0, train: int = TRAIN, test: int = TEST):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(train + test, 28, 28), dtype=np.uint8)
    images[rng.random(images.shape) < 0.6] = 0  # mostly background, like digits
    # unbalanced classes, every class present in train and test
    weights = np.arange(5, 15, dtype=float)
    labels = np.concatenate([np.arange(10), rng.choice(10, train - 10, p=weights / weights.sum()),
                             np.arange(10), rng.choice(10, test - 10)]).astype(np.uint8)
    return images, labels


def write_fake_mnist(directory: Path, *, seed: int = 0, labels_override=None) -> mnist.Layout:
    directory.mkdir(parents=True, exist_ok=True)
    images, labels = fake_arrays(seed)
    if labels_override is not None:
        labels = labels_override
    names = mnist.MNIST_LAYOUT
    specs = [
        write_gzip(directory / names.train_images.name, idx_bytes(images[:TRAIN])),
        write_gzip(directory / names.train_labels.name, idx_bytes(labels[:TRAIN])),
        write_gzip(directory / names.test_images.name, idx_bytes(images[TRAIN:])),
        write_gzip(directory / names.test_labels.name, idx_bytes(labels[TRAIN:])),
    ]
    return mnist.Layout(*specs, train_count=TRAIN, test_count=TEST, val_size=VAL)


def use_layout(monkeypatch, layout: mnist.Layout) -> None:
    monkeypatch.setattr(mnist, "MNIST_LAYOUT", layout)
