"""Write training-step trace fixtures and their expected verification (run from the
repository root, conda env nnlab):

    PYTHONPATH=src python apple/NNLabCore/Tests/NNLabCoreTests/Fixtures/make_steptrace.py

Trains two tiny synthetic runs in a temporary directory (a few hundred milliseconds),
records step traces from them and writes steptrace/<name>/ (bundles) and
steptrace/expected.json (the checks of nnlab.learning.verify_step_trace per bundle).
"""

import io
import json
import shutil
import tempfile
from pathlib import Path

import nnlab.train as train_cli
from nnlab.backends.numpy_steptrace import record_step_trace
from nnlab.learning import read_step_trace, verify_step_trace
from nnlab.learning.bundle import TENSOR_FILE, TRACE_FILE, encode_step_trace

HERE = Path(__file__).resolve().parent / "steptrace"
CONFIG = {
    "schema_version": 1, "seed": 8, "data_seed": 4, "run_name": "fixture",
    "data": {"kind": "gaussian_blobs", "num_samples": 48, "num_features": 5, "num_classes": 3,
             "noise": 0.6, "separation": 3.0},
    "model": {"layer_sizes": [5, 6, 4, 3]},
    "optimizer": {"name": "adam", "learning_rate": 0.02},
    "training": {"epochs": 2, "batch_size": 6, "eval_batch_size": 8},
    "checkpoint": {"root_dir": "runs"},
}


def train(root: Path, **changes) -> Path:
    config = json.loads(json.dumps(CONFIG))
    for section, values in changes.items():
        config[section].update(values)
    config["checkpoint"]["root_dir"] = str(root / "runs")
    (root / "config.json").write_text(json.dumps(config))
    assert train_cli.main(["--config", str(root / "config.json"), "--quiet"],
                          out=io.StringIO(), err=io.StringIO()) == 0
    (run,) = (root / "runs").iterdir()
    return run


def main() -> None:
    shutil.rmtree(HERE, ignore_errors=True)
    HERE.mkdir()
    expected = {}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "adam").mkdir()
        (root / "sgd").mkdir()
        adam = train(root / "adam")
        sgd = train(root / "sgd", optimizer={"name": "sgd", "learning_rate": 0.1},
                    model={"dtype": "float64"})
        traces = {"adam-init": record_step_trace(adam, source="init", steps=3),
                  "sgd-latest": record_step_trace(sgd, source="latest", steps=2)}
    for name, trace in traces.items():
        header, blob = encode_step_trace(trace)
        (HERE / name).mkdir()
        (HERE / name / TRACE_FILE).write_bytes(header)
        (HERE / name / TENSOR_FILE).write_bytes(blob)
        checks = verify_step_trace(read_step_trace(HERE / name)).checks
        expected[name] = {"trace_id": trace.trace_id, "checks": [
            {"stage": c.stage, "passed": c.passed, "max_error": c.max_error, "bound": c.bound,
             "note": c.note} for c in checks]}
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")
    print({name: len(e["checks"]) for name, e in expected.items()})


if __name__ == "__main__":
    main()
