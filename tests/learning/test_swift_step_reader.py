"""The Swift reader and verifier of training-step traces (NNLabCore, Phase 4B) must
reach the same verdicts as Python: which bundles are rejected, and for every valid
bundle the same checks, passing or failing alike, with errors and bounds that agree.

Bundles: real traces of small runs, hand-written header faults, seeded random header
and byte mutations, and seeded value mutations that keep the bundle readable.
"""

import dataclasses
import io
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

import nnlab.train as train_cli
from nnlab.backends.numpy_steptrace import record_step_trace
from nnlab.learning import StepTensor, StepTraceError, verify_step_trace
from nnlab.learning.bundle import TENSOR_FILE, TRACE_FILE, decode_step_trace, encode_step_trace

ROOT = Path(__file__).resolve().parents[2]
BINARIES = [ROOT / "apple" / "NNLabCore" / ".build" / kind / "nnlab-trace" for kind in ("release", "debug")]
BINARY = max((p for p in BINARIES if p.exists()), key=lambda p: p.stat().st_mtime, default=None)
pytestmark = pytest.mark.skipif(BINARY is None, reason="NNLabCore is not built")

CONFIG = {
    "schema_version": 1, "seed": 5, "data_seed": 2, "run_name": "swift",
    "data": {"kind": "gaussian_blobs", "num_samples": 60, "num_features": 4, "num_classes": 3,
             "noise": 0.5, "separation": 3.0},
    "model": {"layer_sizes": [4, 7, 5, 3]},
    "optimizer": {"name": "adam", "learning_rate": 0.01},
    "training": {"epochs": 2, "batch_size": 8, "eval_batch_size": 4},
    "checkpoint": {"root_dir": "runs"},
}


def _train(root: Path, **changes) -> Path:
    config = json.loads(json.dumps(CONFIG))
    for section, values in changes.items():
        config[section].update(values)
    config["checkpoint"]["root_dir"] = str(root / "runs")
    (root / "config.json").write_text(json.dumps(config))
    assert train_cli.main(["--config", str(root / "config.json"), "--quiet"],
                          out=io.StringIO(), err=io.StringIO()) == 0
    (run,) = (root / "runs").iterdir()
    return run


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    adam = _train(tmp_path_factory.mktemp("adam"))
    sgd = _train(tmp_path_factory.mktemp("sgd"), optimizer={"name": "sgd", "learning_rate": 0.1},
                 model={"dtype": "float64"}, training={"drop_last": True})
    return {"adam-init": record_step_trace(adam, source="init", steps=7),
            "adam-latest": record_step_trace(adam, source="latest", steps=2),
            "sgd": record_step_trace(sgd, source="best", steps=3)}


def _python(header: bytes, blob: bytes) -> dict:
    try:
        trace = decode_step_trace(header, blob)
    except StepTraceError as error:
        return {"error": str(error)}
    return {"error": None, "checks": verify_step_trace(trace).checks}


def _swift(paths: list[Path]) -> list[dict]:
    result = subprocess.run([str(BINARY), "step-verify", *map(str, paths)],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode in (0, 3), result.stderr
    return [json.loads(line) for line in result.stdout.splitlines()]


def _close(a, b, relative):
    if a is None or b is None:
        return a is None and b is None
    return a == b or abs(a - b) <= relative * max(abs(a), abs(b))


def _compare(cases: dict[str, tuple[bytes, bytes]], directory: Path) -> dict[str, str]:
    """Write every case, run both readers, return the disagreements (name -> reason)."""
    paths = []
    for index, (header, blob) in enumerate(cases.values()):
        path = directory / f"case{index:04d}"
        path.mkdir()
        (path / TRACE_FILE).write_bytes(header)
        (path / TENSOR_FILE).write_bytes(blob)
        paths.append(path)
    swift = _swift(paths)
    assert len(swift) == len(cases)
    problems = {}
    for (name, (header, blob)), got in zip(cases.items(), swift):
        want = _python(header, blob)
        if (want["error"] is None) != (got["error"] is None):
            problems[name] = f"python {want['error']!r}, swift {got['error']!r}"
            continue
        if want["error"] is not None:
            continue
        checks = got["checks"]
        if [c["stage"] for c in checks] != [c.stage for c in want["checks"]]:
            problems[name] = "different checks"
            continue
        for mine, theirs in zip(want["checks"], checks):
            # Finite differences carry noise far below the 1e-3 tolerance: compare to it.
            if ".gradcheck." in mine.stage:
                same_error = (mine.max_error is None) == (theirs["max_error"] is None) and (
                    mine.max_error is None
                    or abs(mine.max_error - theirs["max_error"]) <= 1e-2 * mine.bound)
            else:
                same_error = _close(mine.max_error, theirs["max_error"], 1e-6)
            if (mine.passed != theirs["passed"] or mine.note != theirs["note"] or not same_error
                    or not _close(mine.bound, theirs["bound"], 1e-9)):
                problems[name] = (f"{mine.stage}: python {mine.passed} {mine.max_error} {mine.bound} "
                                  f"{mine.note!r}, swift {theirs}")
                break
    return problems


def test_real_traces_agree(traces, tmp_path):
    cases = {name: encode_step_trace(trace) for name, trace in traces.items()}
    assert _compare(cases, tmp_path) == {}
    for name, (header, blob) in cases.items():
        assert _python(header, blob)["error"] is None, name


HEADER_FAULTS = {
    "extra key": lambda d: d.update(extra=1),
    "version": lambda d: d.update(version=2),
    "format": lambda d: d.update(format="nnlab-inference-trace"),
    "kind": lambda d: d["steps"][0]["tensors"]["D1"].update(availability="observed"),
    "how": lambda d: d["steps"][0]["tensors"]["A0"].update(how="other"),
    "summary": lambda d: d["steps"][0]["tensors"]["W1.after"]["summary"].update(l2=1.0),
    "summary int": lambda d: d["steps"][0]["tensors"]["y"]["summary"].update(
        min=int(d["steps"][0]["tensors"]["y"]["summary"]["min"])),
    "dtype": lambda d: d["steps"][0]["tensors"]["y"].update(dtype="int32"),
    "shape": lambda d: d["steps"][0]["tensors"]["y"].update(shape=[9]),
    "missing tensor": lambda d: d["steps"][0]["tensors"].pop("dW2"),
    "unknown tensor": lambda d: d["steps"][0]["tensors"].update(
        Q1=d["steps"][0]["tensors"]["A0"]),
    "global step": lambda d: d["steps"][1].update(global_step=9),
    "epoch jump": lambda d: d["steps"][1].update(epoch=d["steps"][1]["epoch"] + 1),
    "optimizer_t": lambda d: d["steps"][0].update(optimizer_t=[0, 2]),
    "optimizer_t gap": lambda d: d["steps"][1].update(optimizer_t=[5, 6]),
    "source kind": lambda d: d["source"].update(kind="best"),
    "private path": lambda d: d.update(run_id="/Users/someone/run"),
    "private key": lambda d: d["environment"].update({"~/x": 1}),
    "alignment": lambda d: d["steps"][0]["tensors"]["A1"]["storage"].update(offset=1),
    "overlap": lambda d: d["steps"][0]["tensors"]["A1"].update(
        {k: d["steps"][0]["tensors"]["Z1"][k] for k in ("storage", "sha256", "summary")}),
    "rows twice": lambda d: d["steps"][0].update(rows=[0] * len(d["steps"][0]["rows"])),
    "rows length": lambda d: d["steps"][0].update(rows=d["steps"][0]["rows"][:-1]),
    "loss bool": lambda d: d["steps"][0].update(loss=True),
    "index": lambda d: d["steps"][0].update(index=2),
    "trace id": lambda d: d.update(trace_id="ABC"),
    "num_parameters": lambda d: d["model"].update(num_parameters=1),
    "layer sizes": lambda d: d["model"].update(layer_sizes=[4, 7, 5, 4]),
    "model dtype": lambda d: d["model"].update(dtype="float16"),
    "optimizer keys": lambda d: d["optimizer"].pop("beta1"),
    "learning rate": lambda d: d["optimizer"].update(learning_rate="0.01"),
    "batch size": lambda d: d["training"].update(batch_size=4),
    "num batches": lambda d: d["training"].update(num_batches=0),
    "in_run": lambda d: d.update(in_run=1),
    "differences": lambda d: d.update(environment_differences=[1]),
    "blob bytes": lambda d: d.update(blob_bytes=d["blob_bytes"] + 64),
    "no steps": lambda d: d.update(steps=[]),
}


def test_hand_written_header_faults_agree(traces, tmp_path):
    header, blob = encode_step_trace(traces["adam-init"])
    cases = {}
    for name, edit in HEADER_FAULTS.items():
        data = json.loads(header)
        edit(data)
        cases[name] = (json.dumps(data, sort_keys=True).encode("ascii"), blob)
    cases["sha"] = (header, b"\xff" * 4 + blob[4:])
    cases["truncated"] = (header, blob[:-8])
    cases["nan"] = (header.replace(b'"in_run":true', b'"in_run":NaN'), blob)
    cases["duplicate"] = (header[:-1] + b',"in_run":true}', blob)
    cases["not json"] = (header[:100], blob)
    assert _compare(cases, tmp_path) == {}
    accepted = sorted(name for name, (h, b) in cases.items() if _python(h, b)["error"] is None)
    assert accepted == ["summary int"]   # 0 == 0.0 in a summary, for both readers


def _paths(value, prefix=()):
    yield prefix
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _paths(item, prefix + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _paths(item, prefix + (index,))


REPLACEMENTS = [None, True, False, -1, 0, 1, 2, 2.5, 1e300, "", "x", "/tmp/x", [], {}, [0, 1]]


def _random_header_case(rng: random.Random, header: bytes) -> bytes:
    data = json.loads(header)
    paths = [p for p in _paths(data) if p]
    # Steps hold most paths; keep the rest from being drowned out.
    path = rng.choice(paths) if rng.random() < 0.5 else rng.choice([p for p in paths if p[0] != "steps"])
    parent = data
    for key in path[:-1]:
        parent = parent[key]
    key = path[-1]
    operation = rng.random()
    if operation < 0.2 and isinstance(parent, dict):
        del parent[key]
    elif operation < 0.3 and isinstance(parent, dict):
        parent[rng.choice(["extra", "Z9", "A0x"])] = rng.choice(REPLACEMENTS)
    elif isinstance(parent[key], int) and not isinstance(parent[key], bool) and operation < 0.6:
        parent[key] += rng.choice([-1, 1, 64])
    else:
        parent[key] = rng.choice(REPLACEMENTS)
    return json.dumps(data, sort_keys=True).encode("ascii")


def test_seeded_header_and_byte_mutations_agree(traces, tmp_path):
    rng = random.Random(2026)
    cases = {}
    for name in ("adam-init", "sgd"):
        header, blob = encode_step_trace(traces[name])
        for index in range(150):
            cases[f"{name} header {index}"] = (_random_header_case(rng, header), blob)
        for index in range(25):
            raw = bytearray(blob)
            raw[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
            cases[f"{name} byte {index}"] = (header, bytes(raw))
    assert _compare(cases, tmp_path) == {}


def _scaled(data: np.ndarray, rng: random.Random) -> np.ndarray:
    data = np.array(data, copy=True)
    flat = data.reshape(-1)
    i = rng.randrange(flat.size)
    kind = rng.choice(["ulp", "small", "medium", "large", "sign"])
    if kind == "ulp":
        flat[i] = np.nextafter(flat[i], np.inf)
    elif kind == "sign":
        flat[i] = -flat[i] if flat[i] != 0 else 1
    else:
        factor = {"small": 1e-6, "medium": 1e-3, "large": 0.5}[kind]
        flat[i] = flat[i] * (1 + factor) + (factor if flat[i] == 0 else 0)
    return data


def test_seeded_value_mutations_agree(traces, tmp_path):
    """Changed values in valid bundles: both verifiers must fail (or pass) the same checks."""
    rng = random.Random(7)
    cases = {}
    for name in ("adam-init", "sgd"):
        trace = traces[name]
        for index in range(100):
            steps = list(trace.steps)
            position = rng.randrange(len(steps))
            step = steps[position]
            tensor = rng.choice(sorted(n for n in step.tensors if n != "y"))
            tensors = dict(step.tensors)
            tensors[tensor] = StepTensor(tensor, _scaled(step.array(tensor), rng))
            steps[position] = dataclasses.replace(step, tensors=tensors)
            if rng.random() < 0.1:
                steps[position] = dataclasses.replace(steps[position], loss=step.loss * 1.001)
            cases[f"{name} {index} {tensor}"] = encode_step_trace(
                dataclasses.replace(trace, steps=tuple(steps)))
    problems = _compare(cases, tmp_path)
    assert problems == {}
    failing = sum(1 for header, blob in cases.values()
                  if any(c.passed is False for c in _python(header, blob)["checks"]))
    assert failing > 100   # most mutations are caught; the comparison covers both outcomes
