# Model export and the Swift engine (Phase 2F)

A trained run is exported once for the app: a Core ML package that runs on the
Neural Engine, the parameters, and a manifest that ties both to the model's
`model_id`. The Swift package `apple/NNLabCore` opens the export, runs it on the
Neural Engine and writes InferenceTrace v1 bundles that the Python reader and
`verify_trace` accept unchanged.

```bash
# export the best checkpoint; parity is checked on the whole validation split
PYTHONPATH=src python -m nnlab.export experiments/runs/<run_id>

# build the Swift package and its command line
cd apple/NNLabCore && swift build -c release && swift test && cd -

# record the per-build Instruments evidence (about 35 s, needs Xcode's xctrace)
PYTHONPATH=src python -m nnlab.export.profile experiments/runs/<run_id>/exports/<export_id> \
    apple/NNLabCore/.build/release/nnlab-trace

# run raw images through the Neural Engine and write one trace per batch of 8
apple/NNLabCore/.build/release/nnlab-trace run <export> images.u8 28 28 <out> [labels.u8]
```

`python -m nnlab.export` exits 0 on success, 1 if the export or the parity check
fails, 2 on usage errors and 3 if the dataset files are unavailable.
`nnlab.export.profile` exits 0 if the build is profiled, 1 if a check failed and
2 on usage or tool errors.

## The export directory

`<run>/exports/<export_id>/` is written into a hidden temporary directory and
renamed into place when complete. It is never overwritten.

| File | Contents |
|---|---|
| `export.json` | canonical JSON manifest, format `nnlab-model-export` version 1 |
| `params.bin` | W1..WL, b1..bL: little-endian float32, C order, `in_out` layout, sorted by name, each at a multiple of 64 bytes with its SHA-256 |
| `model.mlpackage` | ML program with two functions sharing one weight file |
| `samples.json`, `samples.u8` | the validation split's raw inputs and labels, for the app (see below) |
| `profile.json` | optional; written by `nnlab.export.profile` |
| `profile-app.json` | optional; the app process's record (`--app`) |

The package follows D24:

- input `x`, float32 (8, n0), zero-padded to the fixed batch of 8;
- 2-D `linear` layers; compute precision float16; minimum target macOS 15;
- `predict` is the default function and returns `z_L`;
- `trace` returns `a0, z1, a1, ..., z_L`.

Each output row depends only on its own input row, so padding rows are dropped.

Manifest sections:

- **`model`**: `model_id`, spec and provenance, as in traces.
- **`input`**: the raw input's shape and dtype, and the preprocessing steps in trace form (`{"name", "params"}`).
- **`coreml`**:
  - the package digest;
  - the input name;
  - batch, precision and layout;
  - the outputs of each function;
  - the coremltools version.
- **`params`** and **`params_bytes`**.
- **`compute_plan`**: preferred and supported device of every operation, per function.
- **`device_evidence`**: derived from the plan.
- **`parity`**.

`read_export` (Python) and `ModelExport.open` (Swift) apply the same checks:

- canonical JSON, format and version;
- sizes, bounds, alignment and SHA-256 of every parameter;
- that the parameters and spec hash to `model_id`;
- that the package matches its digest.

The package digest is a SHA-256 over every file's length-prefixed relative path
and contents, in sorted path order. Conversion is not deterministic: coremltools
gives each build a fresh program UUID. Two exports of the same model therefore
have different digests, and evidence recorded for one build does not carry over
to another.

## Validation samples

`samples.json` is a canonical JSON manifest. Its fields:

- `format`: `nnlab-export-samples`, version 1;
- `split`: `"val"`;
- `count`, `shape`, `dtype`;
- `file` and its `sha256`;
- `labels`;
- `source_rows`: rows in the MNIST training file;
- `dataset_fingerprint`;
- `model_id`.

`samples.u8` holds the raw pixels in split order. The export writes both files.
For exports made before 3A, run:

```bash
PYTHONPATH=src python -m nnlab.export.samples <export> [--data-dir DIR]
```

That command writes them atomically and never replaces existing files.

The Swift reader `ValidationSamples.open` checks:

- the canonical form;
- the sizes;
- the SHA-256.

A trace of sample `i` records:

- `kind: "dataset_sample"`;
- `split: "val"`;
- `index: i`;
- the source row;
- the dataset fingerprint.

These are the same fields as a trace written by `nnlab.infer`. Only the
validation split is exported; the test split stays out of the app.

## Parity

The export runs every validation sample through the package's `trace` function
with coremltools (compute units CPU_AND_NE). Each sample goes in batches of 8,
from the raw input through the recorded preprocessing. Each batch becomes a
trace that is:

- checked by `verify_trace` against the float32 model;
- compared with the NumPy reference engine.

One failed verification aborts the export and leaves nothing behind. The test
split is never used. `parity` records:

- `verify_failures` (and the first failures);
- the largest error-to-bound ratio per stage;
- the largest absolute logit difference from the reference;
- prediction agreement;
- the accuracy of both engines on the validation split.

## Device evidence (D25)

Every trace records one level. Nothing is claimed from the mere fact that a
model loaded.

| Level | Meaning |
|---|---|
| `none` | CPU only (the NumPy reference, or the Swift engine's `cpuOnly` control) |
| `requested` | Neural Engine compute units, but the compute plan does not put every operation there (small models are placed on the CPU by Core ML) |
| `planned` | MLComputePlan prefers the Neural Engine for every operation of the function that ran |
| `profiled` | planned, plus an Instruments record for this exact build on this machine |

coremltools' compute plan covers only a package's default function. The
manifest's plan is therefore taken per function from each single-function
package before the two are merged. The merge copies the programs unchanged. The
Swift engine computes the plan of the merged package's `trace` function itself
every time it loads the model, and that plan decides the trace's level.

`nnlab.export.profile` records `nnlab-trace bench` with `xctrace` three times.
With `--app`, it records the app's automation mode instead and writes
`--output profile-app.json` ([app.md](app.md)):

1. Neural Engine and Core ML instruments: the Neural Engine must load this
   model's `trace` program.
2. Time Profiler with `cpuAndNeuralEngine`: CPU samples inside prediction must
   include samples in the ANE client, and no samples in CPU compute kernels
   (BNNS, BLAS, Espresso CPU).
3. Time Profiler with `cpuOnly`, as a control: CPU compute kernel samples must be
   present. This shows the classifier would see CPU execution if it happened.

`profile.json` names:

- the package digest;
- `model_id`;
- the macOS version;
- the machine model.

The Swift engine reports `profiled` only when all of them match where it runs
and its own plan is all Neural Engine. Otherwise it reports `planned` or lower.
A new build, a new macOS version or another Mac needs a new profile.

## The Swift package `NNLabCore`

| File | Contents |
|---|---|
| `JSON.swift` | strict JSON parser, canonical encoder identical to Python's `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True)`, floats written as Python's `repr` |
| `Trace.swift` | `InferenceTrace`, strict bundle reader, atomic writer, `summarize` with NumPy's pairwise summation (summaries match Python bit for bit) |
| `ModelExport.swift` | opening and verifying an export |
| `Preprocess.swift` | `flatten`, `to_float`, `normalize`, bit-identical to `nnlab.inference.inputs` |
| `CoreMLEngine.swift` | the engine: compile, plan, run `trace` on the Neural Engine, postprocess, assemble the trace |
| `nnlab-trace` | command line: `read`, `run`, `bench` |

Engine behaviour:

- Every tensor of the model pass (`a0, z1, a1, ..., z_L`) is an output of the
  program. Nothing is recomputed in Swift.
- `a0` is the input as the float16 program saw it. `verify_trace` accepts its
  rounding.
- Softmax, argmax and the ranking are computed on the CPU from the observed
  logits, as in Python.
- Neural Engine outputs pad their rows, so outputs are read with their strides.

The tests use fixtures generated by `Tests/NNLabCoreTests/Fixtures/make_fixtures.py`:

- a 6-5-4-3 export;
- Python traces;
- reference logits;
- doubles paired with their Python `repr`.

A Python test (`tests/export/test_export.py`) runs the built `nnlab-trace`. It
reads the traces Swift wrote with `read_trace` and checks them with
`verify_trace`.
