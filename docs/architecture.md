# Architecture

## Network

`784 → 128 → ReLU → 64 → ReLU → 10 logits` (109,386 parameters).

Batch-first: `X (N, 784)`, `W1 (784, 128)`, `W2 (128, 64)`, `W3 (64, 10)`.
The per-layer equations are documented in `model.py`, `losses.py` and
`optimizers.py`.

## Decisions

| Decision | Reason / consequence |
|---|---|
| He normal weights, zero biases | Suits ReLU. PyTorch's default differs, so Phase 2 must set it explicitly. |
| Weights stored as `(in, out)` | Natural for batch-first NumPy. PyTorch uses `(out, in)`; transpose for parity tests. |
| Cross-entropy from logits (log-sum-exp) | No overflow and no `log(0)`. |
| ReLU'(0) = 0 | Matches PyTorch. |
| Seed or generator is mandatory | No accidentally unseeded model. |
| float32 default, float64 optional | float64 is required for gradient checking. |
| Integer inputs rejected | Catches unscaled `uint8` pixels. |
| `backward` consumes the forward cache | Prevents gradients computed from stale activations. |
| Optimizers are separate from the model | They act on `params` / `grads` dictionaries, in place. |
| Layer sizes configurable | Allows exhaustive gradient checks on a tiny network. |

## Boundaries

`numpy_nn` imports only NumPy, the standard library and itself
(`tests/test_independence.py`). It contains no I/O or application code.

## Threads

`tests/conftest.py` caps BLAS threads at 4. The entry point `nnlab.train` sets
the same variables (unless already set) before importing NumPy.

## Phase 1B: training infrastructure (implemented)

Details: [training.md](training.md).

```
nnlab/train.py          command line: the only module joining the layers below
nnlab/training/         config, seeding, backend contract, metrics, events,
                        trainer, early stopping, checkpoint, runs
nnlab/data/             synthetic data, splits, fingerprints, batching
nnlab/backends/         numpy_backend.py (training) and numpy_reference.py
                        (inference, Phase 2B): the only importers of numpy_nn
nnlab/numpy_nn/         Phase 1A, unchanged except D1 (MLP.logits) and D18
                        (MLP.forward_trace, MLP.from_params)
```

`nnlab.data` imports only the standard library and NumPy; `nnlab.training`
also imports `nnlab.data`, never `numpy_nn`, `backends` or a deep learning
framework (`tests/test_boundaries.py`).

| Decision | Implemented as |
|---|---|
| D1 Evaluation logits | public, non-caching `MLP.logits(x)` |
| D2 Checkpoint format | uncompressed `.npz`, JSON metadata as `uint8`, `allow_pickle=False`, atomic write (temp file, F_FULLFSYNC/fsync, read-back, `os.replace`, directory sync) |
| D3 Resume | at completed epoch boundaries only |
| D4 Configuration | strict JSON, `config_hash` and `trajectory_hash` |
| D5 Seeds | `seed` + `data_seed`, named SeedSequence streams, a fresh shuffle generator per epoch |
| D6 Early stopping | selection always on, stopping off by default |
| D7 Non-finite values | fail fast; never checkpoint after a failure |
| D8 Data pipeline | one shared NumPy pipeline for all backends |
| D9 Test split | never evaluated by `fit()` |
| D10 Generators | Gaussian blobs and 2-D spirals |
| D11 Training metrics | running sample-weighted averages |
| D12 Epoch-0 baseline | on by default, never used for selection |
| D13 Read-only guard | parameters and optimizer arrays read-only in `eval_mode()` |
| D14 Events | append-only `events.jsonl`, console output; no IPC |
| D17 Command line | `python -m nnlab.train --config … [--resume RUN_DIR]` |
| Correction A | a stop between batches restores the full model and optimizer state from before the epoch, verified bit for bit; a KeyboardInterrupt is an abort and is never claimed to be rolled back |
| Correction B | after every optimizer step all parameters and optimizer state arrays (Adam m, v) are checked for finiteness; on failure the backend refuses to continue or export state, so nothing corrupted is checkpointed |
| Stage 6/7 | extending a run is refused when a former final epoch was validated off the `validate_every` schedule; an unfinished last event record is recovered only explicitly, keeping the original file |

## Phase 2B: inference (implemented)

Details: [inference.md](inference.md); design and decisions D18–D23:
[proposals/phase-2a-architecture.md](proposals/phase-2a-architecture.md).

```
nnlab/infer.py          command line: one traced inference from a run directory
nnlab/inference/        ModelSnapshot, inputs, sessions, InferenceTrace v1,
                        trace bundles, derived values, verification
nnlab/backends/numpy_reference.py   ReferenceEngine (MLP.from_params + MLP.forward_trace)
```

| Decision | Implemented as |
|---|---|
| D18 | `MLP.forward_trace(x)` returns the arrays of `_propagate` (no cache change); `MLP.from_params(params, dtype)` builds a model without random initialization |
| D19 | `InferenceTrace` v1: observed / parameter / derived / unavailable values; bundle = canonical `trace.json` + 64-byte-aligned little-endian `tensors.bin`; strict reader |
| D21 | engines implement `InferenceEngine`; accelerated engines will run natively in the app and produce the same schema |
| D22 | `backend.device_evidence.level` ∈ none / requested / planned / profiled; the reference engine reports `none` |
| D23 | no PyTorch backend in Phase 2 |

`nnlab.inference` never imports `numpy_nn`, `backends`, the trainer or run
directories (`tests/test_boundaries.py`).

## Phase 2C–2D

- **2C** (spike, `spikes/ane_feasibility/`): GO for Core ML on the Neural Engine
  with float16, 2-D `linear` layers and a fixed batch of 8 (D24); device evidence
  levels per run and per build (D25); CoreAI optional (D26).
- **2D** (`nnlab/data/mnist.py`, `nnlab/fetch_mnist.py`): verified MNIST files,
  official test set, stratified 5k validation split, train-only normalization;
  `RunConfig` gains `data.kind = "mnist"` without changing the hashes of
  synthetic configurations; inference traces start from the raw pixels.
  `nnlab.data.mnist` imports only NumPy and the standard library.

## Phase 2E–2F

- **2E**: reference MNIST run (`configs/mnist_reference.json`), test accuracy
  0.9733 ([results](results/mnist-reference.md)).
- **2F** (`nnlab/export/`, `apple/NNLabCore/`): the export writes a Core ML
  package (D24), the parameters and a manifest tied to `model_id`, after checking
  parity with `verify_trace` on the whole validation split. The Swift package
  reads and writes InferenceTrace v1 byte-compatibly with Python and runs the
  package's `trace` function on the Neural Engine. Every trace records its device
  evidence (D25); `profiled` needs a matching Instruments record for the build
  ([export.md](export.md), [results](results/mnist-ane.md)).
  `nnlab.export` imports coremltools only inside functions; `inference`,
  `training`, `data`, `numpy_nn` and `backends` never import `nnlab.export`.

## Phase 3A

- `apple/NeuralLab` (D27): a SwiftUI app on top of `NNLabCore`. Exchange with
  Python is files only (D28): run directories, exports with `samples.json`, and
  trace bundles.
- Drawn input is built with `mnist-com-v1` (D31). This is input construction,
  recorded in `input.source`, not a preprocessing step.
- The app process itself is profiled on the Neural Engine (D30,
  [results](results/app-ane.md)).
- English and Polish strings live in a String Catalog (D32).
- See [app.md](app.md).

## Phase 3B

- The network view and neuron inspector display observed trace values and
  parameters as they are.
- Contributions `a(l-1)·W` are computed in `NNLabCore/Derived.swift`. They are
  labelled derived and are bit-identical to `nnlab.inference.derived`, which the
  fixtures check.

## Phase 3C

- The step replay walks `trace.stages` in the recorded order and only displays
  recorded values. The model still ran in one call; the replay says so.
- `NNLabCore/Verify.swift` ports `nnlab.inference.verify.verify_trace` (same
  stages, bounds and pass rules, float16 rounding implemented portably). Pass and
  fail equal Python's; errors and bounds agree to about 1e-8 relative, because
  float64 sums run in a different order than NumPy's BLAS.
- The compare view puts the verification of the trace on screen next to that of
  a second trace of the same input (normally the NumPy reference in
  `<run>/traces`) and their elementwise differences.

## Phase 3D

- The training lab reads `events.jsonl` and nothing else of a training run. It
  never writes, locks or signals the run (D28: files only).
- `NNLabCore/Events.swift` ports `read_events` with all of its rules. Tests run
  hand-written and random logs through both readers and require the same verdicts.
- `EventLogFollower` validates each line as it is completed. It holds back an
  unfinished record, and it starts again when the log is replaced (event-log
  recovery).

## Phase 4A

- `nnlab.learning` holds the TrainingStepTrace v1 contract, its bundles and the
  float64 verifier. Like `nnlab.inference`, it imports no math core and no
  backend (`tests/test_boundaries.py`).
- `nnlab.backends.numpy_steptrace` is the only new module that imports the math
  core. It records by mirroring `train_step` on the backend's observed state, and
  it proves the mirror bit for bit (D35). The frozen 1A/1B code is unchanged.
- Step traces live in `<run>/step_traces/`. Runs, checkpoints and event logs are
  never written (D37). See [learning.md](learning.md).

## Phase 4B

- `NNLabCore/StepTrace.swift` and `StepVerify.swift` port the step-trace reader
  and the float64 verifier. The matrix products use `vDSP_mmulD` (Accelerate).
- A cross-language test feeds Python and Swift the same bundles: real traces,
  header faults and seeded mutations. They must reach the same verdicts.

## Phase 4C

- `NNLabCore/Learning.swift` lists a run's step traces from their headers and
  computes what the Learning view shows: parameter norms, batch predictions, and
  per-sample contributions to one neuron's gradient, whose sum is checked
  against the observed `dW`.
- `NeuralLab/LearningView.swift` is the view. It reads and displays; the only
  computation in it is formatting and colour scales. Liquid Glass styles the
  controls on macOS 26+, with material fallbacks on macOS 15. See
  [app.md](app.md#learning-view-4c).

## Planned, not implemented

- No IPC and no PyTorch backend (D23, D28).
- Inference stays ANE-first: Core ML on the Apple Neural Engine as the primary
  path, CPU as the control; NumPy stays the reference.
