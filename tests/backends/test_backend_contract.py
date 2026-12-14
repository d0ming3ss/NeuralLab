"""The backend contract (`nnlab.training.backend`) and protocol conformance."""

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from backend_helpers import OPTIMIZERS, make_backend

from nnlab.backends import create_backend
from nnlab.backends.numpy_backend import NumpyBackend
from nnlab.training import backend as contract
from nnlab.training.backend import Backend, BackendState, BackendStateError, EvalResult, StepResult
from nnlab.training.config import RunConfig
from nnlab.training.errors import NonFiniteError, TrainingError

SRC = Path(__file__).resolve().parents[2] / "src"


def run_config(optimizer: str = "adam", seed: int = 3) -> RunConfig:
    return RunConfig.from_dict({
        "schema_version": 1,
        "seed": seed,
        "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4,
                 "num_classes": 3, "noise": 0.5, "separation": 2.0},
        "model": {"layer_sizes": [4, 8, 3]},
        "optimizer": {"name": optimizer, "learning_rate": 0.01},
        "training": {"epochs": 1, "batch_size": 8},
    })


# --- protocol conformance -------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_numpy_backend_conforms_to_the_protocol(optimizer):
    backend = make_backend(optimizer)
    assert isinstance(backend, Backend)
    assert backend.name == "numpy"
    assert isinstance(backend.learning_rate, float)


def test_method_signatures_match_the_protocol():
    for name in ("train_step", "eval_batch", "state_dict", "load_state_dict", "describe",
                 "eval_mode"):
        expected = list(inspect.signature(getattr(Backend, name)).parameters)
        actual = list(inspect.signature(getattr(NumpyBackend, name)).parameters)
        assert actual == expected, name
    assert isinstance(inspect.getattr_static(NumpyBackend, "learning_rate"), property)


def test_errors_belong_to_the_training_hierarchy():
    for error in (contract.BatchError, contract.BackendStateError, contract.BackendUsageError):
        assert issubclass(error, TrainingError)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_describe_is_json_data(optimizer):
    description = make_backend(optimizer, learning_rate=0.05).describe()
    assert json.loads(json.dumps(description, allow_nan=False)) == description
    assert description["layer_sizes"] == [4, 8, 6, 3]
    assert description["dtype"] == "float32"
    assert description["num_parameters"] == 4 * 8 + 8 + 8 * 6 + 6 + 6 * 3 + 3
    assert description["optimizer"]["name"] == optimizer
    assert description["optimizer"]["learning_rate"] == 0.05
    assert set(description["versions"]) == {"numpy", "python"}


# --- create_backend -------------------------------------------------------


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_create_backend_builds_the_configured_backend(optimizer):
    backend = create_backend(run_config(optimizer))
    assert isinstance(backend, NumpyBackend)
    assert backend.describe()["layer_sizes"] == [4, 8, 3]
    assert backend.describe()["optimizer"]["name"] == optimizer


def test_create_backend_initializes_from_the_init_stream():
    a = create_backend(run_config(seed=3)).state_dict()
    b = create_backend(run_config(seed=3)).state_dict()
    c = create_backend(run_config(seed=4)).state_dict()
    assert all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays)
    assert not np.array_equal(a.arrays["model.W1"], c.arrays["model.W1"])


def test_create_backend_rejects_other_types():
    with pytest.raises(TypeError):
        create_backend({"backend": "numpy"})


# --- results --------------------------------------------------------------


@pytest.mark.parametrize("cls", [StepResult, EvalResult])
def test_results_normalize_numpy_scalars(cls):
    result = cls(np.float32(1.5), np.int64(3), np.int64(4))
    assert type(result.correct) is int
    assert type(result.size) is int
    loss = result.loss if cls is StepResult else result.loss_sum
    assert type(loss) is float and loss == 1.5


@pytest.mark.parametrize("cls", [StepResult, EvalResult])
@pytest.mark.parametrize(
    "args, error",
    [
        ((float("nan"), 1, 2), NonFiniteError),
        ((float("inf"), 1, 2), NonFiniteError),
        ((-0.5, 1, 2), ValueError),
        ((0.5, 3, 2), ValueError),
        ((0.5, -1, 2), ValueError),
        ((0.5, 0, 0), ValueError),
        ((0.5, True, 2), TypeError),
        ((0.5, 1, 2.0), TypeError),
        (("0.5", 1, 2), TypeError),
    ],
)
def test_results_reject_invalid_values(cls, args, error):
    with pytest.raises(error):
        cls(*args)


def test_results_are_frozen():
    result = StepResult(0.5, 1, 2)
    with pytest.raises(AttributeError):
        result.loss = 0.1


# --- BackendState ---------------------------------------------------------


def test_backend_state_copies_and_freezes_its_inputs():
    source = np.arange(6, dtype=np.float32).reshape(2, 3)
    meta = {"optimizer": {"t": 2}, "layer_sizes": [1, 2]}
    state = BackendState(arrays={"model.W1": source}, meta=meta)

    stored = state.arrays["model.W1"]
    assert not np.shares_memory(stored, source)
    assert not stored.flags.writeable
    source[0, 0] = 99.0
    meta["optimizer"]["t"] = 7
    assert stored[0, 0] == 0.0
    assert state.meta["optimizer"]["t"] == 2
    assert state.meta["layer_sizes"] == (1, 2)

    with pytest.raises(ValueError):
        stored[0, 0] = 1.0
    with pytest.raises(TypeError):
        state.arrays["model.W2"] = source
    with pytest.raises(TypeError):
        state.meta["optimizer"]["t"] = 3
    with pytest.raises(AttributeError):
        state.meta = {}


@pytest.mark.parametrize(
    "arrays, meta",
    [
        ({"a": [1.0, 2.0]}, {}),                       # not an ndarray
        ({"a": np.array(["x"])}, {}),                  # not numeric
        ({1: np.zeros(2)}, {}),                        # non-string name
        ({}, {"x": float("nan")}),                     # NaN is not JSON
        ({}, {"x": object()}),                         # not JSON data
        ({}, {1: "x"}),                                # non-string key
        ([], {}),                                      # not a mapping
    ],
)
def test_backend_state_rejects_malformed_input(arrays, meta):
    with pytest.raises(BackendStateError):
        BackendState(arrays=arrays, meta=meta)


# --- import boundaries ----------------------------------------------------


# The training backend, since Phase 2B the reference inference engine and since
# Phase 4A the training-step recorder (D35).
NUMPY_NN_IMPORTERS = {("backends", "numpy_backend.py"), ("backends", "numpy_reference.py"),
                      ("backends", "numpy_steptrace.py")}


def test_only_the_numpy_backend_modules_import_numpy_nn():
    for path in sorted((SRC / "nnlab").rglob("*.py")):
        if "numpy_nn" in path.parts or path.parts[-2:] in NUMPY_NN_IMPORTERS:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            assert not any(n.startswith("nnlab.numpy_nn") for n in names), path


def test_importing_backends_package_loads_no_implementation():
    code = "import sys, nnlab.backends; print(any(m.startswith('nnlab.numpy_nn') for m in sys.modules))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "False"
