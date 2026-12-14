"""Model export (Phase 2F): Core ML package, params.bin, manifest, parity, integrity.

Tests that convert a model need coremltools and macOS (Core ML runs the parity check);
they use small models, so each conversion takes about a second.
"""

import ast
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nnlab.export import BATCH, EXPORT_FORMAT, ExportError, read_export
from nnlab.export import build as export_build
from nnlab.export import profile as export_profile
from nnlab.export.coreml import plan_evidence, trace_outputs
from nnlab.export.manifest import ALIGNMENT, canonical, package_digest, params_blob
from nnlab.export.samples import read_samples
from nnlab.inference import snapshot_from_params

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
MAC = platform.system() == "Darwin"
needs_coreml = pytest.mark.skipif(not MAC, reason="Core ML parity needs macOS")
STEPS = [{"name": "flatten"}, {"name": "to_float", "dtype": "float32", "scale": 1 / 255},
         {"name": "normalize", "mean": 0.4, "std": 0.3}]


def tiny_model(seed: int = 0, sizes=(6, 5, 4, 3)):
    rng = np.random.default_rng(seed)
    params = {}
    for layer in range(1, len(sizes)):
        params[f"W{layer}"] = (rng.standard_normal((sizes[layer - 1], sizes[layer])) * 0.7).astype(np.float32)
        params[f"b{layer}"] = (rng.standard_normal(sizes[layer]) * 0.2).astype(np.float32)
    return snapshot_from_params(params, provenance={"source": "test"})


def images(n: int = 20, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, 2, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    if not MAC:
        pytest.skip("Core ML parity needs macOS")
    model = tiny_model()
    raw = images()
    directory = export_build.write_export(
        model, tmp_path_factory.mktemp("exports"), raw=raw, labels=np.zeros(len(raw), np.int64),
        steps=STEPS, described={"shape": [2, 3], "dtype": "uint8"})
    return model, directory


def copy(directory: Path, tmp_path: Path) -> Path:
    target = tmp_path / directory.name
    shutil.copytree(directory, target)
    return target


# --- import boundaries -----------------------------------------------------------------


def test_importing_the_package_does_not_import_coremltools():
    code = "import sys, nnlab.export, nnlab.export.build, nnlab.export.profile; " \
           "print('coremltools' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={"PYTHONPATH": str(SRC)}, check=True)
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize("package", ["inference", "training", "data", "numpy_nn", "backends"])
def test_core_packages_do_not_import_the_export(package):
    for path in sorted((SRC / "nnlab" / package).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n == "nnlab.export" or n.startswith("nnlab.export.") for n in names), path


# --- pure parts ------------------------------------------------------------------------


def test_params_blob_is_aligned_hashed_and_sorted():
    model = tiny_model()
    blob, entries = params_blob(model.params)
    assert list(entries) == sorted(model.params)
    for name, entry in entries.items():
        offset, nbytes = entry["storage"]["offset"], entry["storage"]["nbytes"]
        assert offset % ALIGNMENT == 0
        data = blob[offset:offset + nbytes]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert np.array_equal(np.frombuffer(data, "<f4").reshape(entry["shape"]), model.params[name])
    spans = sorted((e["storage"]["offset"], e["storage"]["offset"] + e["storage"]["nbytes"])
                   for e in entries.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_package_digest_covers_paths_and_contents(tmp_path):
    package = tmp_path / "p"
    (package / "a").mkdir(parents=True)
    (package / "a" / "x.bin").write_bytes(b"one")
    (package / "b.json").write_bytes(b"{}")
    first = package_digest(package)
    assert first == package_digest(package)
    (package / "a" / "x.bin").write_bytes(b"onf")
    assert package_digest(package) != first
    (package / "a" / "x.bin").write_bytes(b"one")
    (package / "a" / "x.bin").rename(package / "a" / "y.bin")
    assert package_digest(package) != first


def test_trace_outputs():
    assert trace_outputs(1) == ["a0", "z1"]
    assert trace_outputs(3) == ["a0", "z1", "a1", "z2", "a2", "z3"]


@pytest.mark.parametrize("plan, level", [
    ({"predict": [{"preferred": "ANE"}], "trace": [{"preferred": "ANE"}]}, "planned"),
    ({"predict": [{"preferred": "ANE"}], "trace": [{"preferred": "CPU"}]}, "requested"),
    ({"predict": [{"preferred": "ANE"}], "trace": []}, "requested"),
    ({"predict": [{"preferred": "ANE"}]}, "requested"),
])
def test_plan_evidence_claims_planned_only_for_a_complete_all_ane_plan(plan, level):
    assert plan_evidence(plan)["level"] == level


# --- writing and reading an export -------------------------------------------------------


@needs_coreml
def test_export_holds_package_params_and_manifest(exported):
    model, directory = exported
    assert sorted(p.name for p in directory.iterdir()) == ["export.json", "model.mlpackage",
                                                           "params.bin"]
    header = (directory / "export.json").read_bytes()
    manifest = json.loads(header)
    assert canonical(manifest) == header
    assert manifest["format"] == EXPORT_FORMAT and manifest["export_id"] == directory.name
    assert manifest["model"] == json.loads(json.dumps(model.describe()))
    assert manifest["coreml"]["batch"] == BATCH and manifest["coreml"]["input"] == "x"
    assert manifest["coreml"]["functions"]["trace"]["outputs"] == trace_outputs(3)
    assert manifest["input"]["preprocessing"][1] == {
        "name": "to_float", "params": {"dtype": "float32", "scale": 1 / 255}}
    assert set(manifest["compute_plan"]) == {"predict", "trace"}
    assert all(manifest["compute_plan"].values())
    assert manifest["device_evidence"] == plan_evidence(manifest["compute_plan"])
    parity = manifest["parity"]
    assert parity["samples"] == 20 and parity["traces"] == 3 and parity["verify_failures"] == 0
    assert parity["prediction_agreement"] == 20
    loaded, snapshot = read_export(directory)
    assert snapshot.model_id == model.model_id
    assert all(np.array_equal(snapshot.params[k], model.params[k]) for k in model.params)
    assert not [p for p in directory.parent.iterdir() if p.name.startswith(".")]


@needs_coreml
@pytest.mark.parametrize("damage", ["params", "package", "spacing", "model_id", "size"])
def test_damaged_exports_are_rejected(exported, tmp_path, damage):
    directory = copy(exported[1], tmp_path)
    if damage == "params":
        data = bytearray((directory / "params.bin").read_bytes())
        data[0] ^= 1
        (directory / "params.bin").write_bytes(bytes(data))
    elif damage == "package":
        weights = next((directory / "model.mlpackage").rglob("weight.bin"))
        weights.write_bytes(weights.read_bytes() + b"\0")
    elif damage == "spacing":
        (directory / "export.json").write_bytes(b" " + (directory / "export.json").read_bytes())
    elif damage == "model_id":
        manifest = json.loads((directory / "export.json").read_text())
        manifest["model"]["model_id"] = "sha256:" + "0" * 64
        (directory / "export.json").write_bytes(canonical(manifest))
    else:
        (directory / "params.bin").write_bytes((directory / "params.bin").read_bytes() + b"\0")
    with pytest.raises(ExportError):
        read_export(directory)


@needs_coreml
def test_parity_failure_aborts_without_leaving_files(tmp_path, monkeypatch):
    monkeypatch.setattr(export_build, "parity", lambda *a, **k: {
        "verify_failures": 1, "failures": [{"rows": [0, 8], "stages": ["L1.linear"]}]})
    with pytest.raises(ExportError, match="parity failed"):
        export_build.write_export(tiny_model(), tmp_path, raw=images(8), labels=np.zeros(8),
                                  steps=STEPS, described={"shape": [2, 3], "dtype": "uint8"})
    assert list(tmp_path.iterdir()) == []


# --- the export CLI on a trained (fake) MNIST run -------------------------------------


@needs_coreml
def test_export_cli_on_an_mnist_run(tmp_path, monkeypatch):
    from mnist_fixture import VAL, use_layout, write_fake_mnist

    import nnlab.export.__main__ as export_cli
    import nnlab.train as train_cli

    use_layout(monkeypatch, write_fake_mnist(tmp_path / "raw"))
    config = {"schema_version": 1, "seed": 3, "data": {"kind": "mnist"},
              "model": {"layer_sizes": [784, 16, 10]},
              "optimizer": {"name": "adam", "learning_rate": 0.001},
              "training": {"epochs": 1, "batch_size": 32},
              "checkpoint": {"root_dir": str(tmp_path / "runs")}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert train_cli.main(["--config", str(tmp_path / "config.json"), "--data-dir",
                           str(tmp_path / "raw"), "--quiet"], out=io.StringIO(),
                          err=io.StringIO()) == 0
    (run_dir,) = (tmp_path / "runs").iterdir()

    out, err = io.StringIO(), io.StringIO()
    code = export_cli.main([str(run_dir), "--data-dir", str(tmp_path / "raw")], out=out, err=err)
    assert code == 0, err.getvalue()
    directory = Path(out.getvalue().strip().splitlines()[-1])
    assert directory.parent == run_dir / "exports"
    manifest, snapshot = read_export(directory)
    assert manifest["parity"]["samples"] == VAL and manifest["parity"]["verify_failures"] == 0
    assert manifest["input"]["raw"] == {"shape": [28, 28], "dtype": "uint8"}
    assert [s["name"] for s in manifest["input"]["preprocessing"]] == ["flatten", "to_float",
                                                                       "normalize"]
    assert snapshot.provenance["run_id"] == run_dir.name
    samples, inputs = read_samples(directory)
    assert samples["count"] == VAL and inputs.shape == (VAL, 28, 28) and inputs.dtype == np.uint8
    assert samples["model_id"] == snapshot.model_id
    assert samples["dataset_fingerprint"] == snapshot.provenance["dataset_fingerprint"]

    code = export_cli.main([str(run_dir), "--data-dir", str(tmp_path / "absent")],
                           out=io.StringIO(), err=(err := io.StringIO()))
    assert code == 3 and "data unavailable" in err.getvalue()
    code = export_cli.main([str(tmp_path / "missing")], out=io.StringIO(), err=(err := io.StringIO()))
    assert code == 1


# --- profiling: parsing and refusals (recording needs Instruments; not run here) -----------


def test_stack_categories_classify_prediction_samples(tmp_path):
    xml = tmp_path / "tp.xml"
    xml.write_text("""<trace-query-result><node>
<row><thread id="t1" fmt="Main"><process id="p1" fmt="nnlab-trace (12)"/></thread>
  <backtrace id="b1"><frame id="f1" name="_ANEClient evaluate"/><frame id="f2" name="-[MLModel predictionFromFeatures:]"/></backtrace></row>
<row><thread ref="t1"/><backtrace id="b2"><frame id="f3" name="BNNSFilterApply"/><frame ref="f2"/></backtrace></row>
<row><thread ref="t1"/><backtrace id="b3"><frame id="f4" name="main"/></backtrace></row>
<row><thread id="t2" fmt="Other"><process id="p2" fmt="WindowServer (1)"/></thread><backtrace ref="b2"/></row>
</node></trace-query-result>""")
    assert export_profile.stack_categories(xml, "nnlab-trace") == {
        "ane_client": 1, "cpu_kernels": 1, "outside_prediction": 1}


def test_profile_refuses_to_replace_a_record(tmp_path):
    (tmp_path / "profile.json").write_text("{}")
    err = io.StringIO()
    assert export_profile.main([str(tmp_path), "/bin/true"], out=io.StringIO(), err=err) == 2
    assert "--replace" in err.getvalue()


# --- cross-language: traces written by the Swift engine (when it has been built) ---------


SWIFT = [ROOT / "apple" / "NNLabCore" / ".build" / kind / "nnlab-trace" for kind in ("release", "debug")]


@needs_coreml
@pytest.mark.skipif(not any(p.exists() for p in SWIFT), reason="NNLabCore is not built")
def test_swift_engine_traces_pass_the_python_reader_and_verifier(exported, tmp_path):
    from nnlab.inference import read_trace, verify_trace

    model, directory = exported
    binary = next(p for p in SWIFT if p.exists())
    raw = images(19, seed=5)
    (tmp_path / "images.u8").write_bytes(raw.tobytes())
    result = subprocess.run([str(binary), "run", str(directory), str(tmp_path / "images.u8"), "2", "3",
                             str(tmp_path / "traces")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    bundles = sorted((tmp_path / "traces").iterdir())
    assert len(bundles) == 3
    batches = {hashlib.sha256(raw[i:i + 8].tobytes()).hexdigest(): raw[i:i + 8] for i in (0, 8, 16)}
    for bundle in bundles:
        trace = read_trace(bundle)
        assert verify_trace(trace, model).passed
        assert trace.backend["name"] == "coreml" and trace.model_id == model.model_id
        assert trace.backend["device_evidence"]["level"] in ("requested", "planned", "profiled")
        expected = batches.pop(trace.input["source"]["sha256"])
        assert np.array_equal(trace.values("input"), expected)
    assert not batches


@needs_coreml
@pytest.mark.skipif(not any(p.exists() for p in SWIFT), reason="NNLabCore is not built")
def test_swift_verify_reproduces_python_verify_trace(exported, tmp_path):
    """nnlab-trace verify (the app's verifier) agrees with verify_trace on float16 traces
    from the Neural Engine and float32 traces from the NumPy reference."""
    from nnlab.backends.numpy_reference import ReferenceEngine
    from nnlab.inference import InferenceSession, array_input, read_trace, steps_from_json, verify_trace, write_trace

    model, directory = exported
    binary = next(p for p in SWIFT if p.exists())
    raw = images(11, seed=9)
    (tmp_path / "images.u8").write_bytes(raw.tobytes())
    result = subprocess.run([str(binary), "run", str(directory), str(tmp_path / "images.u8"), "2", "3",
                             str(tmp_path / "traces")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    session = InferenceSession(ReferenceEngine(model), preprocessing=steps_from_json(STEPS), retain=0)
    write_trace(session.run(array_input(raw[:5])), tmp_path / "traces")
    bundles = sorted((tmp_path / "traces").iterdir())
    result = subprocess.run([str(binary), "verify", str(directory), *map(str, bundles)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(lines) == len(bundles) == 3
    precisions = set()
    for bundle, line in zip(bundles, lines):
        trace = read_trace(bundle)
        precisions.add(trace.backend["precision"])
        python = verify_trace(trace, model)
        assert line["trace"] == trace.trace_id and line["passed"] is python.passed is True
        assert [c["stage"] for c in line["checks"]] == [c.stage for c in python.checks]
        for swift, py in zip(line["checks"], python.checks):
            assert swift["passed"] is py.passed, py.stage
            for key, value in (("max_error", py.max_error), ("bound", py.bound)):
                if value is None:
                    assert swift[key] is None
                else:
                    assert swift[key] == pytest.approx(value, rel=1e-9, abs=1e-300), (py.stage, key)
    assert precisions == {"float16", "float32"}


def test_profile_workloads_for_the_cli_and_the_app(tmp_path):
    cli = export_profile.workload(Path("/x/nnlab-trace"), tmp_path, 3.0, "cpuOnly", app=False)
    assert cli == ["/x/nnlab-trace", "bench", str(tmp_path), "3.0", "cpuOnly"]
    app = export_profile.workload(Path("/x/NeuralLab"), tmp_path, 3.0, "cpuAndNeuralEngine", app=True)
    assert app == ["/x/NeuralLab", "-automationExport", str(tmp_path), "-automationBench", "3.0",
                   "-automationUnits", "cpuAndNeuralEngine"]
    err = io.StringIO()
    assert export_profile.main([str(tmp_path), "/bin/true", "--output", "../x.json"], out=io.StringIO(),
                               err=err) == 2


def test_profile_reaps_only_processes_started_during_the_recording(tmp_path):
    import subprocess
    import sys
    from nnlab.export import profile

    script = tmp_path / "sleeper.py"
    script.write_text("import time\ntime.sleep(60)\n")
    binary = Path(sys.executable)
    old = subprocess.Popen([sys.executable, str(script)])
    try:
        before = profile._processes(binary)
        assert old.pid in before
        new = subprocess.Popen([sys.executable, str(script)])
        profile._reap(binary, before)
        assert new.wait(timeout=10) == -9
        assert old.poll() is None
    finally:
        old.kill()
        old.wait()
