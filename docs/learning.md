# Training-step traces (Phase 4)

A training-step trace records K consecutive optimizer steps (1 ≤ K ≤ 32) of a
run, value by value. For each step it holds the batch, the forward pass, the
loss, the backpropagated errors, the gradients, the optimizer state before and
after, the update, and the parameters before and after. The proposal and its
decisions (D33–D40) are in [proposals/phase-4-learning.md](proposals/phase-4-learning.md).

Training stays in NumPy on the CPU. A step trace is never presented as running
on the Neural Engine.

## Recording

```bash
PYTHONPATH=src python -m nnlab.steptrace record --run experiments/runs/<run_id> \
    --source latest --steps 4
PYTHONPATH=src python -m nnlab.steptrace verify experiments/runs/<run_id>/step_traces/<trace_id> \
    --run experiments/runs/<run_id>
```

`--source`:

| Source | Starts from | First step |
|---|---|---|
| `latest` (default) | `checkpoints/latest.npz` | batch 1 of the epoch after the checkpoint |
| `best` | `checkpoints/best.npz` | batch 1 of the epoch after the checkpoint |
| `init` | the run's initial weights (its config and seeds) | step 1 |

The batches are those of `training_batches` for the run's seeds, in the order a
resume (or, for `init`, a fresh run) consumes them. They continue into the next
epoch when an epoch ends. The bundle goes to `<run>/step_traces/<trace_id>/`
(`--out` elsewhere).

**Run directory:** recording writes only the new bundle. It changes no
checkpoint, no `events.jsonl` and no manifest, and it does not take the run's
lock (D37).

**"In run":** the trace says whether the run itself performed these steps. This
is the case when the run's latest checkpoint lies at or after the last recorded
step.
- `init`, and `best` with training continued past the best epoch, are re-executions
  of real steps. On the MNIST reference run, the replayed losses at epoch 1
  batch 43 and 86 and epoch 6 batch 43 and 86 equal the values in `events.jsonl`
  bit for bit.
- `latest` of a finished run is a continuation the run never trained, and the
  command says so.

**Cost (D38):** recording is a short CPU computation. On this machine, 32 MNIST
steps (batch 128) take 1.4 s including all checks, and the bundle is 135 MB.

**Nothing failed is written:** the recorder writes a bundle only if every check
below passes (exit 5 otherwise).

## How the values are obtained

`NumpyBackend` keeps its model private, and the frozen 1A/1B code is not changed
(D35). `nnlab.backends.numpy_steptrace` therefore does the following for each
step:

1. It reads the backend's state with `state_dict()`. These are the parameters
   and optimizer state *before* the step.
2. It builds `MLP.from_params` from exactly those parameters. On the same batch
   it calls the math-core functions `train_step` calls, in the same order:
   `forward_trace` / `forward`, `cross_entropy`, `cross_entropy_grad`, `backward`.
3. It lets the backend take the real step (`train_step`) and reads the state
   *after*.
4. It proves that step 2 mirrored step 3:
   - the loss must equal the loss `train_step` returned;
   - the math core's optimizer, applied to copies of the state before with the
     gradients of step 2, must give the backend's new parameters and moments bit
     for bit.

   If either fails, recording stops (`RecordingError`).

A test injects a 0.1 % error into `backward`, and the recorder refuses.

Two side observations:
- On Adam's first step, scaling a whole gradient tensor leaves most of the update
  unchanged (`m̂/√v̂ = sign(g)`). The refusal then comes from the moments `m` and
  `v`, not from the parameters. This is why the moments are compared too.
- The training data was not used in any other way: every batch is selected by
  `epoch_order`, and it must equal the batch of `training_batches`.

## Contract: TrainingStepTrace v1

```
<trace_id>/
  step_trace.json   canonical JSON (sorted keys, ASCII), format "nnlab.training_step_trace", version 1
  tensors.bin       every tensor, 64-byte aligned, little-endian, C order
```

**Top level:**
- `trace_id`, `created`, `run_id`;
- `source`: the kind; for a checkpoint also its path, SHA-256 of the file, epochs
  completed and step; for `init` the config hash;
- `model`: layer sizes, dtype, parameter count;
- `optimizer` settings;
- `training`: batch size, shuffle, drop_last, batches per epoch;
- `dataset`: kind, fingerprint, train size, dtype;
- `environment` and `environment_differences` (from the checkpoint's);
- `in_run`;
- `steps`.

**Each step:**
- index, epoch, batch, global step;
- `rows` (positions in the training split) and `source_rows` (rows of the
  generated data, or of the MNIST training file);
- `loss` and `loss_after`;
- Adam's `optimizer_t` (before, after);
- its tensors. Each tensor records its availability, how it was obtained, shape,
  dtype, a summary (min, max, mean, l2), storage and SHA-256.

**Tensors of a step** (L layers, N samples):

| Tensor | Kind | How |
|---|---|---|
| `A0`…`A(L−1)`, `Z1`…`ZL` | observed | `MLP.forward_trace` on the observed parameters and batch; `A0` is the batch in the model dtype |
| `y` | observed | labels of the batch |
| `dlogits` | observed | `cross_entropy_grad(ZL, y)`; this is `D_L` |
| `dW_l`, `db_l` | observed | `MLP.backward(dlogits)` |
| `<p>.before`, `<p>.after` | observed | backend `state_dict` |
| `m.<p>.*`, `v.<p>.*` | observed | Adam moments; `.before` is absent at t = 0 (Adam starts from zeros) |
| `D1`…`D(L−1)` | derived | `D_(l−1) = (D_l @ W_lᵀ) ⊙ ReLU'(Z_(l−1))` |
| `loss_per_sample` | derived | `−log_softmax(ZL)[i, y_i]` |
| `<p>.delta` | derived | `<p>.after − <p>.before` |

The step's scalars:
- `loss` is observed (the value `train_step` returned).
- `loss_after` is derived: the loss of the same batch with the new parameters.

The reader rejects:
- unknown or missing tensors;
- a wrong kind;
- shapes and dtypes that are not the contract's;
- steps that do not follow each other;
- an Adam timestep that does not continue;
- mismatched hashes or summaries;
- overlapping or misaligned storage;
- non-finite numbers;
- duplicate JSON keys;
- user-specific paths.

## Verification

### Float64 checks

`nnlab.learning.verify_step_trace` uses only the trace. Every stage is recomputed
in float64 from the trace's own inputs to that stage. It is then compared with a
rounding bound (u = unit roundoff of the model dtype). So a fault is reported at
the stage where it happens. The exact bounds are in the module docstring.

| Check | Rule |
|---|---|
| `L{l}.linear`, `L{l}.relu` | as for inference traces: γ(n+2)·(\|A\|·\|W\| + \|b\|); ReLU exact |
| `loss`, `loss.per_sample` | float64 log-softmax with a per-sample bound |
| `dlogits` | (softmax64 − onehot)/N within 40u/N |
| `D{l}` | recurrence within γ(n+2)·(\|D\|·\|W\|ᵀ); exactly 0 where ReLU was inactive |
| `dW{l}`, `db{l}` | Aᵀ·D and ΣD within γ(N+2) bounds |
| `gradcheck.{p}` | central differences of the float64 loss on 16 entries per parameter (8 largest, 8 spread evenly over the tensor), relative error ≤ 1e-3 with floor 1e-4·max(1, \|L\|); entries whose perturbation flips a ReLU are skipped and counted |
| `adam.m.{p}`, `adam.v.{p}`, `adam.{p}` (or `sgd.{p}`) | the update formula in float64 within float32 bounds |
| `delta.{p}` | exact |
| `chain` | state before = previous state after, bit for bit |
| `loss_after` | float64 forward with the new parameters, within 1e-5·max(1, \|loss\|) |

Two tolerances are measured, not derived:

- **`loss_after`:** this is a float32 forward pass through all layers.
  - Its tolerance is not a rounding bound, and the check says so.
  - The worst error seen was 1 % of the tolerance.
- **The gradient check:** it compares float32 gradients with float64 finite
  differences.
  - The worst error seen was 1.9e-4: 0.19 of the tolerance, on 32 MNIST steps
    after training.

### Python-only checks

| Check | What it does |
|---|---|
| `*.exact` (`exact_checks`) | recomputes forward, loss, gradients, `D_l` (including `A(l−1)ᵀ·D_l == dW_l`) and the optimizer update with the math core, bit for bit |
| `*.batch`, `*.replay` (`replay_checks`) | regenerates each batch from the run's config and compares it with `A0` and `y`; then a fresh backend from the same source repeats the steps, and its state must equal the trace bit for bit |

Bit-exact results are expected only in the recording environment (same NumPy and
BLAS build and threads, as for resume). Elsewhere these checks report "not
checked". They never report a pass.

A replay also needs the source checkpoint file unchanged. A run resumed after
recording has a new `latest.npz`, and its replay then reports "not checked".

The bit-exact and replay checks stay in Python: they need the math core, and the
run with its data.

### Swift (4B)

NNLabCore reads step traces (`StepTraceBundle.read`) and runs the float64 checks
(`verifyStepTrace`):

```bash
apple/NNLabCore/.build/release/nnlab-trace step-verify <bundle>...
```

It prints one canonical JSON line per bundle: `{trace, error, passed, checks}`.

**Same verdicts as Python.** The Swift reader accepts exactly what the Python
reader accepts, and the Swift verifier reports the same checks with the same
notes, passing or failing alike. `tests/learning/test_swift_step_reader.py` runs
both on the same input:

- 3 real traces;
- 41 hand-written header faults;
- 350 seeded random header and byte mutations;
- 200 seeded value mutations.

They agree on every case.

**Errors and bounds.** They agree to 1e-6 relative, except in the gradient check.
There the finite differences carry noise of up to about 1e-7 in absolute terms,
four orders of magnitude below the tolerance. NumPy's BLAS and
`vDSP_mmulD` sum in different orders, and `exp`/`log` come from different
libraries.

**Changes to Python made for the port:**
- The gradient check samples its second half of entries evenly over the tensor
  (`spread_entries`), not with NumPy's random generator, so Swift samples the
  same entries.
- A non-finite expected value fails its check with a note in both languages. For
  example, a negative `v` makes the square root NaN.

On the real traces of this machine, Swift verifies 32 MNIST steps (1535 checks)
in 0.8 s.

### App (4C)

The app's Learning view shows step traces: see [app.md](app.md#learning-view-4c).
Its one new check, that the samples' contributions `A[s, :]·D[s, j]` add up to the
observed `dW[:, j]` of the selected neuron, is `NNLabCore.neuronGradient`. A Swift
test runs it for every neuron of every step of both fixtures and makes it fail for
a changed gradient.

## Results on this machine

All checks passed on every recorded trace:

| Run | Source | Steps | Checks | Largest error / bound |
|---|---|---|---|---|
| MNIST reference | init | 8 | 439 | adam 0.42, D2 0.23 |
| MNIST reference | best (epoch 5) | 4 | 219 | adam 0.38 |
| MNIST reference | latest (epoch 10) | 32 | 1759 | adam 0.47, gradcheck 0.19 |
| smoke | init | 4 | 219 | adam 0.33, D2 0.33 |

Every check also has a mutation test. A changed value in one stage fails that
stage's checks, for example:
- `Z1` → `L1.linear`;
- `D1` → `D1`, `dW1`, `db1`;
- `m.W1.after` → `adam.m.W1`, `adam.W1`.

A one-ulp change in a gradient passes every float64 bound, but it fails the
bit-exact checks (`tests/learning/test_step_trace.py`).

## Code

| File | Contents |
|---|---|
| `src/nnlab/learning/trace.py` | `StepTrace`, `Step`, `StepTensor`, tensor names and kinds, validation |
| `src/nnlab/learning/bundle.py` | writer and strict reader |
| `src/nnlab/learning/verify.py` | float64 verification (portable) |
| `src/nnlab/backends/numpy_steptrace.py` | recorder, bit-exact checks, replay (the only new module importing the math core) |
| `src/nnlab/steptrace.py` | command line |
| `tests/learning/test_step_trace.py` | recording, contract, reader, mutations, command line |
| `apple/NNLabCore/Sources/NNLabCore/StepTrace.swift` | Swift reader (4B) |
| `apple/NNLabCore/Sources/NNLabCore/StepVerify.swift` | Swift float64 verifier (4B) |
| `apple/NNLabCore/Sources/NNLabCore/Learning.swift` | listing, norms, neuron contributions for the app (4C) |
| `apple/NeuralLab/NeuralLab/LearningView.swift` | Learning view (4C) |
| `tests/learning/test_swift_step_reader.py` | Python and Swift give the same verdicts |
