"""Regenerate the NNLabCore test fixtures (run from the repository root, conda env nnlab):

    PYTHONPATH=src python apple/NNLabCore/Tests/NNLabCoreTests/Fixtures/make_fixtures.py

- export/          a 6-5-4-3 MLP with fixed weights exported by nnlab.export (2x3 uint8
                   images; flatten, to_float 1/255, normalize), parity on 24 samples,
                   which are also stored as its validation samples
- traces/          Python reference-engine traces of those samples (batches 1, 3, 8)
- images.u8        the 24 images; labels.u8 their labels
- reference.json   NumPy float64 logits per sample and the preprocessed model input
- float_repr.txt   is made separately (doubles and Python's repr), see JSONTests
"""

import json
import shutil
from pathlib import Path

import numpy as np

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.export.build import write_export
from nnlab.inference import InferenceSession, array_input, snapshot_from_params, steps_from_json, write_trace

HERE = Path(__file__).resolve().parent
STEPS = [{"name": "flatten"}, {"name": "to_float", "dtype": "float32", "scale": 1 / 255},
         {"name": "normalize", "mean": 0.4, "std": 0.3}]


def main() -> None:
    rng = np.random.default_rng(2026)
    sizes = (6, 5, 4, 3)
    params = {}
    for layer in range(1, len(sizes)):
        params[f"W{layer}"] = (rng.standard_normal((sizes[layer - 1], sizes[layer])) * 0.7).astype(np.float32)
        params[f"b{layer}"] = (rng.standard_normal(sizes[layer]) * 0.2).astype(np.float32)
    model = snapshot_from_params(params, provenance={"source": "fixture", "generator": "make_fixtures.py"})
    images = rng.integers(0, 256, (24, 2, 3), dtype=np.uint8)
    reference = ReferenceEngine(model)
    session = InferenceSession(reference, preprocessing=steps_from_json(STEPS), retain=0)
    labels = np.array([int(session.run(array_input(img[None])).values("prediction")[0]) for img in images],
                      dtype=np.uint8)

    for name in ("export", "traces"):
        shutil.rmtree(HERE / name, ignore_errors=True)
    scratch = HERE / ".exports"
    shutil.rmtree(scratch, ignore_errors=True)
    built = write_export(model, scratch, raw=images, labels=labels, steps=STEPS,
                         described={"shape": [2, 3], "dtype": "uint8"},
                         samples={"rows": np.arange(len(images)) + 1000,
                                  "dataset_fingerprint": "sha256:" + "0" * 64})
    built.rename(HERE / "export")
    shutil.rmtree(scratch)

    for start, count in ((0, 1), (1, 3), (4, 8)):
        write_trace(session.run(array_input(images[start:start + count])), HERE / "traces")
    images.tofile(HERE / "images.u8")
    labels.tofile(HERE / "labels.u8")
    rows = [session.run(array_input(img[None])) for img in images]
    (HERE / "reference.json").write_text(json.dumps({
        "model_id": model.model_id,
        "logits": [r.values("z3")[0].astype(float).tolist() for r in rows],
        "model_input": [r.values("pre.3")[0].astype(float).tolist() for r in rows],
    }, indent=1) + "\n")
    print(model.model_id)


if __name__ == "__main__":
    main()
