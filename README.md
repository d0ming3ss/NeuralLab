# Neural Network Lab

A laboratory for seeing what a neural network actually computes: a NumPy
engine written from scratch, whose real internal values (activations,
pre-activations, logits, probabilities) are recorded as inference traces; a Swift
engine that runs the trained model on the Apple Neural Engine and records the
same traces; and a native macOS application that displays them.

**Status**

| Phase | Contents | State |
|---|---|---|
| 1A | NumPy mathematical core: MLP, ReLU, cross-entropy, SGD, Adam, gradient checks | done |
| 1B | Training infrastructure on synthetic data: configuration, data pipeline, backend contract, trainer, early stopping, events, checkpoints, resume, command line | done |
| 2B | Inference: model snapshots, `InferenceTrace` v1, NumPy reference engine, trace bundles, verification, command line | done |
| 2C | Neural Engine feasibility spike: Core ML placement, profiling, parity ([report](spikes/ane_feasibility/REPORT.md)) | done (GO) |
| 2D | MNIST: verified download, strict IDX reading, 55k/5k/10k split, train-only normalization, traces from raw pixels | done |
| 2E | MNIST reference run: 784-128-64-10, test accuracy 0.9733 ([results](docs/results/mnist-reference.md)) | done |
| 2F | Core ML export with parity, Swift `NNLabCore` (trace reader/writer, Neural Engine engine), Instruments evidence ([results](docs/results/mnist-ane.md)) | done |
| 3A | SwiftUI app: library, inference lab (drawing, validation samples, trace files), evidence badge, trace saving, Polish localisation; the app process profiled on the Neural Engine ([app](docs/app.md), [results](docs/results/app-ane.md)) | done |
| 3B | network view (z and a of every layer from the trace), neuron inspector with derived contributions equal to Python bit for bit ([app](docs/app.md)) | done |
| 3C | step replay over the trace's stage list; compare view with a Swift port of `verify_trace` that agrees with Python ([app](docs/app.md)) | done |
| 3D | training lab: charts, epochs, sessions and checkpoints from `events.jsonl`, followed live; strict reader equal to Python's ([app](docs/app.md)) | done |
| 4A | training-step traces: K optimizer steps value by value (forward, loss, backprop, gradients, Adam state, update), recorder that proves it mirrors the backend, float64 verification, replay bit for bit ([learning](docs/learning.md)) | done |
| 4B | Swift reader and float64 verifier for step traces (`nnlab-trace step-verify`), the same verdicts as Python on real traces and 600 mutations ([learning](docs/learning.md#swift-4b)) | done |
| 4C | Learning view in the app: step overview, batch, neuron gradients and the samples that made them, checked contributions, Liquid Glass, Polish ([app](docs/app.md#learning-view-4c)) | done |

The MNIST model runs on the Neural Engine from Swift and inside the app, profiled
with Instruments in both cases, and its traces pass the Python verifier. Training runs only
when you start it yourself; data is downloaded only by `nnlab.fetch_mnist`.

## Setup

```bash
conda env create -f environment.yml   # only if `nnlab` does not exist yet
conda activate nnlab
```

The package is not installed into the environment. Tests find it through
`pythonpath` in `pyproject.toml`; elsewhere set `PYTHONPATH=src`.

## Tests

```bash
python -m pytest                     # synthetic data only, a few seconds
python -m pytest -s -k gradients     # print gradient-check errors
```

The tests run a few tiny synthetic training sessions (60–600 samples).

## MNIST data

```bash
PYTHONPATH=src python -m nnlab.fetch_mnist        # 4 files, about 11 MB, into data/mnist/raw
```

Each file is verified by size and SHA-256 before it is kept (`data/` is
git-ignored). A configuration selects MNIST with `"data": {"kind": "mnist"}` and
`model.layer_sizes` from 784 to 10; `--data-dir DIR` points `nnlab.train` and
`nnlab.infer` elsewhere. Details: [docs/training.md](docs/training.md#mnist-datamnistpy-phase-2d).

## Training a synthetic run

```bash
PYTHONPATH=src python -m nnlab.train --config configs/synthetic_smoke.json
```

This trains a small MLP on Gaussian blobs for a few epochs (about a second)
and creates `experiments/runs/<run_id>/` (git-ignored):

```
manifest.json           run summary: status, configuration and hashes, dataset, sessions
events.jsonl            every event, one JSON object per line (the authoritative log)
checkpoints/latest.npz  state after the most recent completed epoch
checkpoints/best.npz    state at the best validation epoch
```

Press Ctrl-C once to stop after the current batch (the unfinished epoch is
rolled back and the run stays resumable); press it again to abort.

### Resuming

```bash
PYTHONPATH=src python -m nnlab.train --config configs/synthetic_smoke.json \
    --resume experiments/runs/<run_id>
```

`--config` is required again; only `training.epochs`,
`training.log_every_n_batches`, `run_name` and `checkpoint.root_dir` may
differ. To extend a finished run, raise `training.epochs`. Differences in the
environment (NumPy version, BLAS, thread settings, platform) are listed, and
the continuation is then not claimed to be bit-identical. If a crash left an
unfinished last line in `events.jsonl`, add `--recover-event-log` (the
original file is kept).

Exit codes: 0 completed or early-stopped, 2 usage, 3 configuration, 4 run or
resume rejected, 5 training failed, 6 interrupted (resumable), 130 aborted,
1 internal error.

### Tracing an inference

```bash
PYTHONPATH=src python -m nnlab.infer --run experiments/runs/<run_id> --split val --index 0
```

Loads `checkpoints/best.npz`, runs one validation sample through the NumPy
reference engine and writes a trace bundle (`trace.json` + `tensors.bin`) to
`experiments/runs/<run_id>/traces/<trace_id>/`, with every layer's real
pre-activations and activations. See [docs/inference.md](docs/inference.md).

### Tracing training steps

```bash
PYTHONPATH=src python -m nnlab.steptrace record --run experiments/runs/<run_id> --source init --steps 8
```

Re-executes 8 optimizer steps of the run from its initial weights (or after
`best` / `latest`), with the run's own batches. It writes every value of each
step to `experiments/runs/<run_id>/step_traces/<trace_id>/` only after all checks
pass, including a bit-exact replay. Nothing in the run is changed. See
[docs/learning.md](docs/learning.md).

### Running on the Neural Engine

```bash
PYTHONPATH=src python -m nnlab.export experiments/runs/<run_id>
cd apple/NNLabCore && swift build -c release && cd -
apple/NNLabCore/.build/release/nnlab-trace run <export> images.u8 28 28 <out>
```

Exports the model to Core ML (parity checked on the validation split) and runs it
from Swift on the Neural Engine, writing InferenceTrace v1 bundles. See
[docs/export.md](docs/export.md), including how to record the Instruments
evidence.

### The app

```bash
cd apple/NeuralLab
xcodebuild -project NeuralLab.xcodeproj -scheme NeuralLab -configuration Debug \
  -derivedDataPath build/DerivedData build
open build/DerivedData/Build/Products/Debug/NeuralLab.app --args -runsFolder "$PWD/../../experiments/runs"
```

Draw a digit or pick a validation sample. The app runs it on the Neural Engine
and shows every recorded stage and the output. The Network view shows every
layer's recorded values. The neuron inspector shows which inputs drove a neuron.
Save Trace writes a bundle that the Python verifier accepts. See [docs/app.md](docs/app.md).

![The app](docs/images/app-draw.jpg)

### Inspecting results

```bash
cat experiments/runs/<run_id>/manifest.json
PYTHONPATH=src python -c "
from nnlab.training.checkpoint import read_checkpoint
c = read_checkpoint('experiments/runs/<run_id>/checkpoints/best.npz')
print(c.epochs_completed, c.selector, [r['val'] for r in c.history][-1])"
```

`docs/training.md` describes reading the event log and every field.

## Layout

```
src/nnlab/numpy_nn/   Phase 1A math core (frozen)
src/nnlab/data/       synthetic generators, splits, fingerprints, batching
src/nnlab/training/   config, seeds, backend contract, metrics, events, trainer,
                      early stopping, checkpoints, run directories
src/nnlab/inference/  models, inputs, sessions, InferenceTrace, bundles, verification
src/nnlab/learning/   TrainingStepTrace, bundles, float64 verification
src/nnlab/backends/   NumPy training backend, NumPy reference inference engine,
                      training-step recorder
src/nnlab/export/     Core ML export, parity, Instruments profiling (coremltools)
src/nnlab/train.py    training command line
src/nnlab/infer.py    inference command line
src/nnlab/steptrace.py training-step trace command line
apple/NNLabCore/      Swift package: trace bundles, exports, Neural Engine engine,
                      drawing rasteriser, library scanning
apple/NeuralLab/      SwiftUI app (Xcode project)
configs/              example configuration
tests/                unit and integration tests, import-boundary tests
docs/                 architecture.md, training.md, inference.md, learning.md, export.md,
                      app.md, results/
```

See [docs/architecture.md](docs/architecture.md), [docs/training.md](docs/training.md),
[docs/inference.md](docs/inference.md), [docs/learning.md](docs/learning.md),
[docs/export.md](docs/export.md) and [docs/app.md](docs/app.md).

## License

MIT — see [LICENSE](LICENSE).
