"""Helpers for the inference tests (imported by module name)."""

import io
import json
from pathlib import Path

import numpy as np

import nnlab.train as train_cli
from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import InferenceSession, array_input, snapshot_from_params
from nnlab.numpy_nn.model import MLP

SIZES = (6, 9, 5, 4)

RUN_CONFIG = {
    "schema_version": 1, "seed": 3, "data_seed": 11, "run_name": "infer",
    "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4, "num_classes": 3,
             "noise": 0.5, "separation": 3.0},
    "model": {"layer_sizes": [4, 8, 3]},
    "optimizer": {"name": "adam", "learning_rate": 0.01},
    "training": {"epochs": 3, "batch_size": 8, "eval_batch_size": 4},
    "checkpoint": {"root_dir": "runs"},
}


def make_params(seed=0, sizes=SIZES, dtype=np.float32):
    """He-initialized weights and non-zero biases (zero biases would hide bias faults)."""
    params = dict(MLP(sizes, rng=seed, dtype=dtype).params)
    rng = np.random.default_rng(seed + 100)
    for name in list(params):
        if name.startswith("b"):
            params[name] = rng.standard_normal(params[name].shape).astype(dtype)
    return params


def make_model(seed=0, sizes=SIZES, dtype=np.float32):
    return snapshot_from_params(make_params(seed, sizes, dtype), provenance={"source": "test"})


def make_input(n=1, seed=1, width=SIZES[0], dtype=np.float32, label=None):
    x = np.random.default_rng(seed).standard_normal((n, width)).astype(dtype)
    return array_input(x, label=label)


def run_trace(model=None, sample=None, **session_options):
    model = model or make_model()
    session = InferenceSession(ReferenceEngine(model), **session_options)
    return session.run(sample or make_input()), model, session


def train_tiny_run(root: Path) -> Path:
    """A real 3-epoch synthetic run created through the training CLI; returns its directory."""
    config = json.loads(json.dumps(RUN_CONFIG))
    config["checkpoint"]["root_dir"] = str(root / "runs")
    path = root / "config.json"
    path.write_text(json.dumps(config))
    code = train_cli.main(["--config", str(path), "--quiet"], out=io.StringIO(), err=io.StringIO())
    assert code == 0
    (run,) = (root / "runs").iterdir()
    return run
