"""Export a trained run: package, parameters, plan, parity on the validation split, manifest.

The export is written into a hidden temporary directory next to the target and
renamed into place only when complete; nothing existing is overwritten. Parity
runs every validation sample through the package's "trace" function (Core ML,
CPU_AND_NE) from the raw input through the recorded preprocessing, checks each
trace with `verify_trace` against the model and compares it with the NumPy
reference. Any verification failure aborts the export. The test split is not used.
"""

import datetime
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.data import build_dataset, mnist
from nnlab.export.coreml import (
    MIN_TARGET,
    CoreMLPythonEngine,
    build_package,
    plan_evidence,
    trace_outputs,
)
from nnlab.export.manifest import (
    BATCH,
    EXPORT_FORMAT,
    EXPORT_VERSION,
    MANIFEST_FILE,
    PACKAGE_DIR,
    PARAMS_FILE,
    ExportError,
    canonical,
    package_digest,
    params_blob,
)
from nnlab.export.samples import write_samples
from nnlab.inference import InferenceSession, array_input, load_model, steps_from_json, verify_trace
from nnlab.inference.model import ModelSnapshot
from nnlab.training.seeding import RandomStreams


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with open(path, "rb") as file:
                os.fsync(file.fileno())


def validation_inputs(model: ModelSnapshot, data_dir: str | PathLike[str] | None, *,
                      with_rows: bool = False):
    """(raw validation inputs, labels, preprocessing JSON, raw input description), and
    with `with_rows` also the dataset rows of the samples and the dataset fingerprint."""
    config = model.source_config
    if config is None:
        raise ExportError("the model has no source configuration")
    dataset = build_dataset(config.data, RandomStreams.from_config(config), data_dir=data_dir)
    if dataset.fingerprint != model.provenance.get("dataset_fingerprint"):
        raise ExportError("the rebuilt dataset does not match the model's dataset fingerprint")
    if config.data.kind == "mnist":
        images, _ = mnist.load_raw(mnist.DEFAULT_DATA_DIR if data_dir is None else data_dir)
        raw = images[dataset.val.indices]
        steps = dataset.provenance["preprocessing"]
        described = {"shape": list(mnist.IMAGE_SHAPE), "dtype": "uint8"}
    else:
        raw = dataset.val.X
        steps = []
        described = {"shape": [model.layer_sizes[0]], "dtype": raw.dtype.name}
    if with_rows:
        return raw, dataset.val.y, steps, described, dataset.val.indices, dataset.fingerprint
    return raw, dataset.val.y, steps, described


def parity(model: ModelSnapshot, engine: CoreMLPythonEngine, raw: np.ndarray, labels: np.ndarray,
           steps: list[dict[str, Any]], progress: Callable[[str], None]) -> dict[str, Any]:
    preprocessing = steps_from_json(steps)
    accelerated = InferenceSession(engine, preprocessing=preprocessing, retain=0)
    reference = InferenceSession(ReferenceEngine(model), preprocessing=preprocessing, retain=0)
    failures, ratios, logit_diff = [], {}, 0.0
    agree = correct_coreml = correct_reference = 0
    for start in range(0, len(raw), BATCH):
        sample = array_input(raw[start:start + BATCH])
        trace = accelerated.run(sample)
        verification = verify_trace(trace, model)
        if not verification.passed:
            failures.append({"rows": [start, start + len(sample.x)],
                             "stages": [c.stage for c in verification.failures]})
        for check in verification.checks:
            if check.max_error is not None and check.bound:
                ratios[check.stage] = max(ratios.get(check.stage, 0.0),
                                          check.max_error / check.bound)
        ref = reference.run(sample)
        z = trace.values(f"z{model.num_layers}").astype(np.float64)
        logit_diff = max(logit_diff, float(np.abs(z - ref.values(f"z{model.num_layers}")).max()))
        y = labels[start:start + BATCH]
        agree += int((trace.values("prediction") == ref.values("prediction")).sum())
        correct_coreml += int((trace.values("prediction") == y).sum())
        correct_reference += int((ref.values("prediction") == y).sum())
        if start % 1000 == 0:
            progress(f"parity     {start}/{len(raw)}")
    n = len(raw)
    return {
        "split": "val", "samples": n, "batch": BATCH, "traces": -(-n // BATCH),
        "verify_failures": len(failures), "failures": failures[:10],
        "max_error_to_bound": {k: float(f"{v:.3g}") for k, v in sorted(ratios.items())},
        "max_abs_logit_diff_vs_reference": float(f"{logit_diff:.6g}"),
        "prediction_agreement": agree,
        "accuracy_coreml": correct_coreml / n, "accuracy_reference": correct_reference / n,
        "compute_units": "cpuAndNeuralEngine", "engine": "coremltools",
    }


def write_export(model: ModelSnapshot, root: str | PathLike[str], *, raw: np.ndarray,
                 labels: np.ndarray, steps: list[dict[str, Any]], described: dict[str, Any],
                 samples: dict[str, Any] | None = None,
                 progress: Callable[[str], None] = lambda _: None) -> Path:
    """Export `model` into `<root>/<export_id>`, with parity checked on (raw, labels)
    through the recorded preprocessing `steps` (flat JSON, as in dataset provenance).
    With `samples` ({"rows", "dataset_fingerprint"}), (raw, labels) are also stored
    for the app (nnlab.export.samples)."""
    import coremltools as ct

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    export_id = uuid.uuid4().hex
    target = root / export_id
    scratch = Path(tempfile.mkdtemp(prefix=f".{export_id}.", dir=root))
    try:
        blob, entries = params_blob(model.params)
        (scratch / PARAMS_FILE).write_bytes(blob)
        progress(f"package    converting (float16, linear, batch {BATCH}, predict + trace)")
        package, plan = build_package(model, scratch)
        evidence = plan_evidence(plan)
        progress(f"plan       {evidence['level']}: {evidence['detail']}")
        result = parity(model, CoreMLPythonEngine(model, package, evidence=evidence),
                        raw, labels, steps, progress)
        if result["verify_failures"]:
            raise ExportError(f"parity failed: {result['verify_failures']} traces did not "
                              f"verify (first: {result['failures'][0]})")
        manifest = {
            "format": EXPORT_FORMAT, "version": EXPORT_VERSION, "export_id": export_id,
            "created": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            + "Z",
            "model": model.describe(),
            "input": {"raw": described,
                      "preprocessing": [{"name": s.name, "params": dict(s.params())}
                                        for s in steps_from_json(steps)]},
            "coreml": {
                "package": PACKAGE_DIR, "package_sha256": package_digest(package),
                "input": "x", "batch": BATCH, "precision": "float16", "layout": "linear",
                "functions": {"predict": {"outputs": [f"z{model.num_layers}"]},
                              "trace": {"outputs": trace_outputs(model.num_layers)}},
                "default_function": "predict", "minimum_deployment_target": MIN_TARGET,
                "coremltools": ct.__version__,
            },
            "params": entries, "params_bytes": len(blob),
            "compute_plan": plan, "device_evidence": evidence, "parity": result,
        }
        (scratch / MANIFEST_FILE).write_bytes(canonical(manifest))
        if samples is not None:
            write_samples(scratch, raw=raw, labels=labels, rows=samples["rows"],
                          dataset_fingerprint=samples["dataset_fingerprint"],
                          model_id=model.model_id)
        _fsync_tree(scratch)
        if target.exists():
            raise ExportError("the export directory already exists")
        os.rename(scratch, target)
        return target
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def export_run(run: str | PathLike[str], *, kind: str = "best",
               data_dir: str | PathLike[str] | None = None,
               out: str | PathLike[str] | None = None,
               progress: Callable[[str], None] = lambda _: None) -> Path:
    """Export a run's model, parity on its validation split; returns `<out>/<export_id>`
    (default out: `<run>/exports`)."""
    model = load_model(run, kind=kind)
    raw, labels, steps, described, rows, fingerprint = validation_inputs(model, data_dir,
                                                                       with_rows=True)
    return write_export(model, Path(out) if out is not None else Path(run) / "exports",
                        raw=raw, labels=labels, steps=steps, described=described,
                        samples={"rows": rows, "dataset_fingerprint": fingerprint},
                        progress=progress)
