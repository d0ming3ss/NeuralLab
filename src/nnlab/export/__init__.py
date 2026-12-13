"""Model export for the native app: Core ML package, parameters and manifest (Phase 2F).

An export directory holds everything the app needs to run and inspect one model:

    export.json       canonical JSON manifest (format EXPORT_FORMAT, version 1):
                      model (model_id, spec, provenance), preprocessing, the
                      Core ML package description, parameter storage, compute plan,
                      parity results against the model, device evidence
    params.bin        W1..WL, b1..bL as in trace bundles: 64-byte aligned,
                      little-endian, C order, sorted by name, each with SHA-256
    model.mlpackage   ML program with two functions sharing the weights (D24):
                      "predict" -> z_L; "trace" -> a0, z1, a1, ..., z_L;
                      float16 compute, 2-D `linear` layers, fixed batch BATCH

`coremltools` is imported only inside the functions that need it, so importing
this package costs nothing. Nothing in `nnlab.inference`, `nnlab.training` or
`nnlab.data` imports this package (tests/test_boundaries.py).
"""

from nnlab.export.manifest import (
    BATCH,
    EXPORT_FORMAT,
    EXPORT_VERSION,
    ExportError,
    read_export,
)

__all__ = ["BATCH", "EXPORT_FORMAT", "EXPORT_VERSION", "ExportError", "read_export"]
