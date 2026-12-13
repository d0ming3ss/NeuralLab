# Neural Network Lab

A laboratory for seeing what a neural network actually computes: a NumPy
engine written from scratch, whose real internal values (activations,
pre-activations, logits, probabilities) are recorded as inference traces, and —
planned — a native macOS application that displays them, with inference on the
Apple Neural Engine.

**Status**

| Phase | Contents | State |
|---|---|---|
| 1A | NumPy mathematical core: MLP, ReLU, cross-entropy, SGD, Adam, gradient checks | done |
| 1B | Training infrastructure on synthetic data: configuration, data pipeline, backend contract, trainer, early stopping, events, checkpoints, resume, command line | done |
| 2B | Inference: model snapshots, `InferenceTrace` v1, NumPy reference engine, trace bundles, verification, command line | done |
| later | Core ML / Neural Engine feasibility, MNIST, Core ML export, SwiftUI app | **not implemented** |

There is no MNIST loader yet, nothing downloads data, and nothing runs on the
Neural Engine yet. Training runs only
when you start it yourself.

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
src/nnlab/backends/   NumPy training backend, NumPy reference inference engine
src/nnlab/train.py    training command line
src/nnlab/infer.py    inference command line
configs/              example configuration
tests/                unit and integration tests, import-boundary tests
docs/                 architecture.md, training.md
```

See [docs/architecture.md](docs/architecture.md), [docs/training.md](docs/training.md)
and [docs/inference.md](docs/inference.md).

## License

MIT — see [LICENSE](LICENSE).
