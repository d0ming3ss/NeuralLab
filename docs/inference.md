# Inference and `InferenceTrace` (Phase 2B)

This document describes the inference layer as implemented: inference models,
inputs, sessions, the `InferenceTrace` v1 record, trace bundles on disk,
verification and the `nnlab.infer` command line. Design and decisions:
[proposals/phase-2a-architecture.md](proposals/phase-2a-architecture.md)
(D18–D23, accepted 2026-12-13).

Implemented: the NumPy reference engine, synthetic and MNIST inputs (MNIST
traces start from the raw 28×28 pixels, Phase 2D). The Neural Engine was
evaluated in the Phase 2C spike (`spikes/ane_feasibility/REPORT.md`, D24–D26).
**Not implemented:** the product Core ML export, Neural Engine execution in the
product, the Swift trace reader, the SwiftUI application, IPC. Every reference
trace says it did not involve the Neural Engine (`device_evidence.level = "none"`).

## Principle

A trace records what an engine actually computed. Every value is classified:

| Availability | Meaning | Data in the trace |
|---|---|---|
| `observed` | produced by the executing engine in this run | yes |
| `parameter` | a weight or bias, referenced through the `model_id` | no (the model holds it) |
| `derived` | computed afterwards from observed values by a named formula | yes, with `formula` and `sources` |
| `unavailable` | the engine did not expose it | no; `reason` is required |

Nothing is ever filled in. A viewer must show `unavailable` values as
unavailable and must label `derived` values as derived.

## Modules

```
nnlab/inference/trace.py     TensorRecord, Stage, InferenceTrace: the contract and its validation
nnlab/inference/model.py     ModelSnapshot, model_id, load_model (from checkpoints)
nnlab/inference/inputs.py    InputSample, dataset_input, dataset_sample, array_input; ToFloat, Normalize, Flatten
nnlab/inference/session.py   stage plan, InferenceEngine protocol, InferenceSession, StepRun
nnlab/inference/derived.py   neuron_contributions (derived values)
nnlab/inference/verify.py    verify_trace: independent float64 check with rounding bounds
nnlab/inference/bundle.py    write_trace / read_trace: trace.json + tensors.bin
nnlab/backends/numpy_reference.py   ReferenceEngine (the only inference code importing numpy_nn)
nnlab/infer.py               command line
```

Boundaries (`tests/test_boundaries.py`): `nnlab.inference` imports only the
standard library, NumPy, itself, `nnlab.data` and the read-side training
modules `checkpoint`, `config`, `seeding`, `events`, `errors` — never
`numpy_nn`, `backends`, the trainer or run directories. Only
`backends/numpy_backend.py` and `backends/numpy_reference.py` import `numpy_nn`.

## Models

`load_model(run_dir, kind="best")` (or a checkpoint path) reads the checkpoint
with the full validation of `read_checkpoint`, keeps `model.W1 … model.bL`,
drops the optimizer state, and returns a `ModelSnapshot` with read-only
parameters, a spec (layer sizes, ReLU hidden layers, logits output, dtype,
`(in, out)` weight layout) and provenance (run id, checkpoint kind, epoch,
trajectory hash, dataset fingerprint and data settings).

`model_id = "sha256:" + SHA-256(canonical JSON of {format "nnlab-model", version
1, spec, per-array dtype/shape/SHA-256})`. It depends on weights and
architecture only, so the same weights give the same id wherever they are
executed (later: the Core ML model in the app).

The reference engine builds its model with `MLP.from_params` (D18): no random
initialization, parameters copied.

## Inputs and preprocessing

- `dataset_input(config, split, index, data_dir=..., expected_fingerprint=...)`
  rebuilds the run's dataset from its stored configuration and checks that its
  fingerprint equals the model's. It returns the sample and its preprocessing:
  for synthetic data the sample is the model input and there is none; for MNIST
  the sample is the raw `(1, 28, 28)` uint8 image and the preprocessing is the
  dataset's recorded pipeline (`flatten`, `to_float` ×1/255, `normalize` with the
  train-split statistics), so `a0` is bit-identical to the training row. The
  source records split, index, source row and fingerprint (and `"dataset":
  "mnist"`). `dataset_sample(...)` returns only the sample. `val` is the CLI
  default; `test` must be asked for explicitly.
- `steps_from_json(steps)` builds steps from their JSON description.
- `array_input(x)` wraps a given array (a drawing, later); its source is the
  SHA-256 of the bytes, never a path.
- Preprocessing steps (`ToFloat(dtype, scale)`, `Normalize(mean, std)`,
  `Flatten()`) are pure functions with JSON parameters; each becomes a stage
  with its own observed output.

## Stages and modes

For L layers: `input`, `pre.1 … pre.K`, `model.input` (→ `a0`),
`L1.linear` (→ `z1`), `L1.relu` (→ `a1`), …, `LL.linear` (→ `zL`, the logits),
`post.softmax` (→ `probabilities`), `post.argmax` (→ `prediction`, `ranking`).
Linear stages list their parameters as inputs (`a0, W1, b1`).

- **Instant** — `InferenceSession(engine).run(sample)` executes everything.
- **Step** — `run = session.start(sample)`; `run.next()` returns the next stage.
  Input and preprocessing stages execute one at a time. The model executes in
  **one pass** when its first stage is requested (`backend.model_pass =
  "single"`), and its stages are then revealed one by one; postprocessing runs
  once at `post.softmax`. Every revealed value comes from that one execution.
  Model and postprocessing stages therefore have no per-stage duration (`note`
  says so); `timing.model_pass_ns` and `timing.postprocess_ns` hold the totals.
  `run.trace()` before the end is an incomplete trace (`complete: false`,
  outputs `null`) with only executed stages.
- **Animated** (future UI) — a replay of a finished trace; never a new computation.

Postprocessing in the reference engine: probabilities with the math core's
`softmax`, prediction = first argmax of the logits (as `MLP.predict`), ranking
= classes by descending logit with ties in class order.

Sessions keep the last `retain` finished traces (default 256) and refuse traces
over `max_trace_bytes` (default 64 MiB). A one-sample trace of the 784-128-64-10
MLP holds about 5 KB of tensor data; parameters (≈ 427 KB) are never copied
into traces.

## Derived values

`neuron_contributions(trace, model, layer, neuron, sample=0)` returns the
contributions `a(l-1)[i] · Wl[i, j]` as a `derived` record, the bias, the
observed `z_l[j]` and the residual `Σ contributions + b − z` (float64). The
residual is non-zero only by rounding (≈ 1e-7 for float32). Add the record to a
trace with `trace.with_tensor(record)`.

## Verification

`verify_trace(trace, model)` recomputes each stage in float64 from the trace's
own observed inputs and the model's parameters:

| Stage | Check |
|---|---|
| model.input | `a0` is the preprocessed input as the backend precision represents it: exactly the cast, or, for a narrower precision, representable and within half an ulp (the Neural Engine rounds exact ties away from zero, NumPy to even) |
| Lℓ.linear | `|z − (a·W + b)| ≤ γ_(n+2) · (|a|·|W| + |b|)`, u = unit roundoff of the backend precision, n = fan-in |
| Lℓ.relu | `a == max(z, 0)` exactly |
| post.softmax | `|p − softmax64(z)| ≤ 32u`; rows sum to 1 within `C·4u` |
| post.argmax | prediction = first argmax; ranking = stable descending order |

Unavailable values make a check `unchecked`, never `passed`. The tests inject
eight kinds of engine faults (dropped bias, wrong weights, wrong wiring, leaky
ReLU, stale input, a 1e-3 logit shift, softmax over the wrong axis, argmin
instead of argmax); each is caught at its stage. The same check is meant for
Core ML / Neural Engine traces later, with their precision.

## Trace bundles

```
<directory>/<trace_id>/
    trace.json    canonical JSON (sorted keys, no whitespace, ASCII)
    tensors.bin   every observed/derived tensor, 64-byte aligned, little-endian, C order
```

`trace.json` has: `format` ("nnlab-inference-trace"), `version` (1), `trace_id`
(32 hex), `created` (UTC), `mode`, `complete`, `model` {model_id, spec,
provenance}, `backend` {name, precision, versions, function, compute_units,
device_evidence {level: none | requested | planned | profiled, detail},
model_pass}, `input` {source, preprocessing}, `stages` [{id, kind, layer,
inputs, outputs, duration_ns, note}], `tensors` {id: {role, availability,
shape, dtype, reason, parameter, formula, sources, summary, storage {offset,
nbytes} | null, sha256 | null}}, `expected_tensors`, `output` {logits,
probabilities, prediction, ranking}, `timing`, `blob_bytes`.

Writing goes through a hidden temporary directory that is fsynced and renamed
into place; an existing bundle is never overwritten. A partial and the final
trace of one step run share their `trace_id`, so they go to different
directories. Reading is strict: exact keys, canonical form, version, sizes,
alignment, bounds, overlaps, SHA-256 of every tensor, summaries, no
user-specific paths, no pickle. `tensors.bin` can be memory-mapped and each
tensor viewed in place.

## Command line

```bash
PYTHONPATH=src python -m nnlab.infer --run experiments/runs/<run_id> \
    [--checkpoint best|latest] [--split val|train|test] [--index N] [--data-dir DIR] \
    [--out DIR] [--quiet]
```

`--data-dir` is the directory with the MNIST files (default `data/mnist/raw`).

Loads the model, regenerates the sample, runs the reference engine (with the
dataset's preprocessing), writes the
bundle to `<out>/<trace_id>/` (default `<run>/traces/`) and prints each stage
with its shape and statistics, the logits, the ranking with probabilities, the
prediction against the label and the model-pass time. Absolute paths are
printed as `<path>`. Exit codes: 0 success, 1 internal error, 2 usage, 3 input
rejected, 4 model rejected. It never trains and changes nothing but the new bundle.

```python
from nnlab.inference import load_model, dataset_input, InferenceSession, verify_trace
from nnlab.backends.numpy_reference import ReferenceEngine

model = load_model("experiments/runs/<run_id>")
given = dataset_input(model.source_config, "val", 0,
                      expected_fingerprint=model.provenance["dataset_fingerprint"])
trace = InferenceSession(ReferenceEngine(model), preprocessing=given.preprocessing).run(given.sample)
trace.values("a1"), trace.predicted_class, verify_trace(trace, model).passed
```

## Known limitations

- Only the NumPy reference engine; device evidence is always `none`.
- Step mode reveals the stages of one model pass; it does not pause between layers.
- Model and postprocessing stages have no per-stage timing (one pass each).
- Only MLPs with ReLU hidden layers (the architecture of Phases 1–2).
- `dataset_input` rebuilds the whole dataset for each call (MNIST: about 0.6 s, the files
  are verified each time).
- Directory fsync after writing a bundle is best effort.
