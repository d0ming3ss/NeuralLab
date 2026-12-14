"""Regenerate the derived-values fixtures (run from the repository root, conda env nnlab):

    PYTHONPATH=src python apple/NNLabCore/Tests/NNLabCoreTests/Fixtures/make_derived.py

- derived/model.json   a 200-140-9-3 MLP (fan-ins below 8, up to 128 and above 128, so
                       every branch of NumPy's pairwise summation is used), parameters
                       as float32 values in in_out C order
- derived/traces/      one NumPy reference trace of 3 samples
- derived/expected.json  nnlab.inference.derived.neuron_contributions for chosen
                       (layer, neuron, sample): values, bias, observed, residual
"""

import json
import shutil
from pathlib import Path

import numpy as np

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import InferenceSession, array_input, snapshot_from_params, steps_from_json, write_trace
from nnlab.inference.bundle import read_trace
from nnlab.inference.derived import neuron_contributions

HERE = Path(__file__).resolve().parent / "derived"
STEPS = [{"name": "flatten"}, {"name": "to_float", "dtype": "float32", "scale": 1 / 255},
         {"name": "normalize", "mean": 0.25, "std": 0.35}]
CASES = [(1, 0, 0), (1, 77, 2), (1, 139, 1), (2, 0, 0), (2, 8, 2), (3, 0, 1), (3, 2, 2)]


def main() -> None:
    rng = np.random.default_rng(314)
    sizes = (200, 140, 9, 3)
    params = {}
    for layer in range(1, len(sizes)):
        scale = 1 / np.sqrt(sizes[layer - 1])
        params[f"W{layer}"] = (rng.standard_normal((sizes[layer - 1], sizes[layer])) * scale).astype(np.float32)
        params[f"b{layer}"] = (rng.standard_normal(sizes[layer]) * 0.1).astype(np.float32)
    model = snapshot_from_params(params, provenance={"source": "fixture", "generator": "make_derived.py"})
    images = rng.integers(0, 256, (3, 10, 20), dtype=np.uint8)
    session = InferenceSession(ReferenceEngine(model), preprocessing=steps_from_json(STEPS), retain=0)

    shutil.rmtree(HERE, ignore_errors=True)
    (HERE / "traces").mkdir(parents=True)
    bundle = write_trace(session.run(array_input(images)), HERE / "traces")
    trace = read_trace(bundle)

    (HERE / "model.json").write_text(json.dumps({
        "model_id": model.model_id,
        "layer_sizes": list(sizes),
        "params": {name: [float(v) for v in array.ravel()] for name, array in sorted(params.items())},
    }) + "\n")
    expected = []
    for layer, neuron, sample in CASES:
        c = neuron_contributions(trace, model, layer, neuron, sample=sample)
        expected.append({"layer": layer, "neuron": neuron, "sample": sample,
                         "values": [float(v) for v in c.record.data],
                         "bias": c.bias, "observed": c.observed, "residual": c.residual,
                         "id": c.record.id, "formula": c.record.formula})
    (HERE / "expected.json").write_text(json.dumps({"trace": bundle.name, "cases": expected}, indent=1) + "\n")
    print(model.model_id, bundle.name)


if __name__ == "__main__":
    main()
