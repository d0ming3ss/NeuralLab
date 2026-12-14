"""Write the expected verify_trace results for the existing fixture traces (run from the
repository root, conda env nnlab; regenerate after make_fixtures.py or make_derived.py):

    PYTHONPATH=src python apple/NNLabCore/Tests/NNLabCoreTests/Fixtures/make_verify.py

verify.json maps "<folder>/<trace id>" to the checks of nnlab.inference.verify.verify_trace:
the 6-5-4-3 export's Python traces (traces/) and the 200-140-9-3 trace (derived/traces/).
"""

import json
from pathlib import Path

import numpy as np

from nnlab.export.manifest import read_export
from nnlab.inference import snapshot_from_params, verify_trace
from nnlab.inference.bundle import read_trace

HERE = Path(__file__).resolve().parent


def checks(trace, model):
    return [{"stage": c.stage, "passed": c.passed, "max_error": c.max_error, "bound": c.bound, "note": c.note}
            for c in verify_trace(trace, model).checks]


def main() -> None:
    _, export_model = read_export(HERE / "export")
    spec = json.loads((HERE / "derived" / "model.json").read_text())
    sizes = spec["layer_sizes"]
    params = {}
    for layer in range(1, len(sizes)):
        params[f"W{layer}"] = np.array(spec["params"][f"W{layer}"], dtype=np.float32).reshape(sizes[layer - 1], sizes[layer])
        params[f"b{layer}"] = np.array(spec["params"][f"b{layer}"], dtype=np.float32)
    derived_model = snapshot_from_params(params, provenance={"source": "fixture", "generator": "make_derived.py"})
    assert derived_model.model_id == spec["model_id"]
    expected = {}
    for folder, model in (("traces", export_model), ("derived/traces", derived_model)):
        for bundle in sorted((HERE / folder).iterdir()):
            expected[f"{folder}/{bundle.name}"] = checks(read_trace(bundle), model)
    (HERE / "verify.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")
    print(len(expected), "traces")


if __name__ == "__main__":
    main()
