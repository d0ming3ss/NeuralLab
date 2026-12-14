# Phase 4 — Proposal: how the network learns (training-step traces)

Status: **accepted by the owner on 2026-12-14 (D33–D40, as recommended).**
Date: 2026-12-14.

Evidence levels as in Phase 2A: **[source]** read in the current tree,
**[runtime]** observed on this machine, **[assumption]** to be settled by a named
stage.

## 1. Objective

Phases 2 and 3 show what the trained network *does*: one inference, value by
value, on the Neural Engine. Phase 4 shows how it *learns*: one optimizer step,
value by value, as the real training code performs it. The step is recorded as a
**TrainingStepTrace**: forward pass, loss, backpropagated errors, gradients, Adam
state, update and new weights. It is verified the way inference traces are, and
the app can inspect it.

The questions the lab should answer from recorded values:

- Which samples of the batch pushed a neuron's weights, and in which direction?
- How large are the gradients in each layer (gradient flow), and how does Adam
  rescale them?
- What did one step change: weights, logits, loss on the same batch?
- How does that look at the first steps from the initial weights, compared with a
  step after training?

## 2. Principles (unchanged)

- Only values the code really produced are *observed*. Recomputed values are
  *derived* and labelled. Nothing is invented. There is no smoothing or
  interpolation.
- NumPy stays the reference. Training runs on the CPU in NumPy. A step trace is
  never presented as running on the Neural Engine; R2 is about inference and is
  unchanged.
- Phase 1A (`numpy_nn`) and the 1B training contracts stay frozen. The recorder
  uses their public API only (D35).
- Files only between Python and the app (D28).
- Nothing writes into a run's checkpoints or `events.jsonl`. Step traces go to
  `<run>/step_traces/<trace_id>/`.

## 3. What the code offers today [source]

- `MLP.forward_trace(x)` returns every layer input `A0…A(L−1)` and pre-activation
  `Z1…ZL` without touching the backward cache.
- `MLP.backward(dlogits)` returns `dW`, `db` for every layer. It does not return
  the per-layer errors `D_l = dL/dZ_l`. Those are recomputed by the recorder from
  the formula in its docstring. They are derived, and they are checked:
  `A(l−1)ᵀ·D_l` must equal the observed `dW_l` bit for bit, with the same NumPy
  call order.
- `NumpyBackend.train_step` is forward → cross-entropy → backward → finiteness
  checks → `Adam.step`. `state_dict()` exposes `m`, `v` and `t`.
- A checkpoint holds the parameters, the Adam state and the data-ordering state
  (`_ordering_meta`). `data.batching.epoch_order` gives the exact order of the
  next epoch, as a resume uses it. So "the next real step after a checkpoint" can
  be reconstructed exactly.
- A new run's initial weights come from the config and the seed scheme
  `seedseq-spawnkey-v1`, so "the first step of a fresh model" can be
  reconstructed too.

## 4. The TrainingStepTrace v1 contract (4A)

A bundle like an inference trace: `step_trace.json` (canonical JSON, schema 1),
plus one raw little-endian file per tensor, with sizes and SHA-256 recorded.

**Source** (exactly one of):
- `checkpoint`: run id, checkpoint path (`best` or `latest`), its digest, and
  the epoch;
- `init`: the run's config digest and seeds (the step from the initial weights).

**Steps:** `K` consecutive optimizer steps, 1 ≤ K ≤ 32 (default 1). Each is
identified by epoch, batch, global step, and the training-split row indices of
its samples.

For every step, the tensors below are recorded. "Observed" means a value of the
training code itself; "derived" means recomputed by the recorder and labelled.

| Tensor | Shape | Kind |
|---|---|---|
| `x`, `labels` | batch × 784, batch | observed (the batch the training code consumed) |
| `A0…A(L−1)`, `Z1…ZL` | per layer | observed (`forward_trace`) |
| `loss`, `loss_per_sample` | 1, batch | observed / derived |
| `dlogits` | batch × C | observed (`cross_entropy_grad`) |
| `D1…DL` | per layer | derived (checked against `dW`) |
| `dW_l`, `db_l` | as the parameters | observed (`backward`) |
| `m_l`, `v_l` before and after, `t` | as the parameters | observed (`state_dict`) |
| `ΔW_l`, `Δb_l` | as the parameters | derived (after − before) |
| `W_l`, `b_l` before and after | as the parameters | observed |
| `loss_after` on the same batch | 1 | derived (forward with the new weights) |

Size for the MNIST model, batch 128: about 109k parameters × 8 arrays plus
activations, about 4 MB per step. A limit of 32 steps keeps a bundle under
150 MB. The memory rules follow 2A §6.3: the app memory-maps tensor files and loads one step at a time.

## 5. Verification (4A Python, 4B Swift)

`verify_step_trace`, like `verify_trace`, checks each stage against bounds, or
exactly where the computation is deterministic:

1. **Replay:** a fresh `NumpyBackend` is loaded from the same source and runs the
   same K batches with `train_step`. Parameters and Adam state after each step
   must equal the trace bit for bit.
2. **Forward:** the same rounding bounds as `verify_trace`, for every layer.
3. **Backprop:** `dlogits = (softmax − onehot)/batch` within the softmax bound.
   For each layer, `Aᵀ·D` must equal `dW` bit for bit, and `ΣD` must equal `db`.
4. **Gradient check:** central finite differences in float64 on a fixed, seeded
   sample of parameters per layer. The relative-error bound is chosen in 4A from
   measurement and recorded; this is the existing `tests/gradcheck.py` method.
5. **Adam:** the update formula recomputed in float64 against `ΔW` within a
   float32 bound.

The Swift port in NNLabCore must give the same verdicts as Python on fixtures and
on random mutations, as the event reader does in 3D.

## 6. The app: Learning view (4C)

A run's sidebar gets a **Learning** row listing its step traces. If there are
none, it shows the command that writes one. The view is read-only.

- **Step overview:**
  - loss before → after on the same batch;
  - gradient norm and update norm per layer (gradient flow);
  - Adam's effective step size `|ΔW| / |dW|` per layer.
- **Batch:** the samples as images, with label, prediction and loss each. Hovering
  a sample shows its share in a selected neuron's gradient.
- **Neuron:** for a selected neuron of any layer:
  - incoming `dW`, `m`, `v` and `ΔW` as images (28×28 in layer 1, as in 3B);
  - its error `D` per sample;
  - the samples ranked by their contribution to `dW` (derived:
    `A(l−1)[s]·D_l[s]` summed over the batch is `dW`, and this sum is checked).
- **Steps:** with K > 1, the same neuron through K steps: weights, gradients and
  loss.
- **Compare:** an `init` trace next to a `checkpoint` trace of the same layer
  shows how gradients shrink as the model trains.

## 7. Stages and acceptance

| Stage | Content | Acceptance |
|---|---|---|
| **4A** | TrainingStepTrace v1 contract, recorder `python -m nnlab.steptrace --run … --source latest\|best\|init --steps K`, writer/reader, `verify_step_trace`, docs | every check passes on the smoke and MNIST runs; replay bit-identical; mutation tests fail the right check |
| **4B** | NNLabCore reader and verifier (Swift port), `nnlab-trace step-verify` | same verdicts as Python on fixtures and seeded mutations |
| **4C** | Learning view in the app, Polish strings | window screenshots; neuron contributions sum to the observed `dW`; nothing shown that the trace does not hold |

Each stage ends with tests, docs, screenshots, a report and a stop for
acceptance and commit (as D29).

## 8. Risks

- **Size:** large K or larger models make bundles big. Mitigated by the K ≤ 32
  limit and a size check before writing.
- **Exactness of replay** [assumption]: bit-identical replay assumes the same
  NumPy/BLAS build and thread settings as the run. The trace records the
  environment. A mismatch is reported as such, not as a pass. 4A settles this on
  this machine.
- **Derived D_l:** they come from a formula, not from `backward`. The bit-exact
  `Aᵀ·D = dW` check ties them to the observed gradients. If that check cannot be
  bit-exact (a different BLAS call shape), it falls back to a rounding bound, and
  the docs say so.

## 9. Decisions requested

| ID | Decision | Recommendation |
|---|---|---|
| D33 | The topic of Phase 4 is training-step traces ("how the network learns"), as in §1. | Accept |
| D34 | A new contract, TrainingStepTrace v1, separate from InferenceTrace v1 (which stays unchanged). | Accept |
| D35 | The recorder uses only the public API of `numpy_nn`, the backend, checkpoints and batching. No change to the frozen 1A/1B code; `D_l` is derived and checked against `dW`. | Accept |
| D36 | Sources: the next K steps after a run's `best` or `latest` checkpoint, or the first K steps from the run's initial weights; 1 ≤ K ≤ 32. | Accept |
| D37 | Step traces are written only under `<run>/step_traces/`. Runs, checkpoints and event logs are never modified. | Accept |
| D38 | Recording a step trace is a short CPU computation (well under a minute for K ≤ 32 on MNIST). It may run without separate approval, like `nnlab.infer`; it is not a training job. | Accept, or require approval per recording |
| D39 | The app may show training-split images of a recorded batch. The test split stays hidden. | Accept |
| D40 | Stage order 4A → 4B → 4C, each with its own acceptance and commit. | Accept |

## 9a. Implementation notes (4A)

Refinements made in 4A, within D33–D40 (details in [../learning.md](../learning.md)):

- **Forward and backward values:**
  - They come from an `MLP` built from the backend's observed parameters.
  - The calls are the ones `train_step` makes, in the same order.
  - The recorder proves the mirror on every step: the loss must be equal, and the
    implied update must equal the backend's new state bit for bit. Otherwise it
    writes nothing.
  - They are labelled observed, with how they were obtained.
- **Tensors not stored:**
  - The raw batch `x`: `A0` is the batch in the model dtype, and `rows` /
    `source_rows` name its samples.
  - `D_L`: it is `dlogits`.
- **Adam:** on its first step there is no `m`/`v` "before"; Adam starts from zeros.
- **Recording:** checks run before writing; a trace that fails is not written.
- **Checks only Python can run:** bit-exact recomputation and replay. They need
  the math core, and the run with its data. The Swift port (4B) covers the
  float64 checks.
- **Measured tolerances:** the gradient check uses 1e-3 and `loss_after` uses
  1e-5·max(1, |loss|). The worst measured values are 19 % and 1 % of these.
- **Size:** 32 MNIST steps take 135 MB (limit 256 MiB per bundle).

## 10. Not part of Phase 4

- Training from the app, or changing how `nnlab.train` trains.
- Training on the Neural Engine or GPU. Core ML on-device updates
  (`MLUpdateTask`) are not used; training stays NumPy.
- Per-epoch weight snapshots of past runs. They would need a change to the
  checkpoint policy, which would be its own proposal.
- Other models (for example convolutional), other datasets, CoreAI (D26), iOS
  and distribution.

## 11. Alternatives considered

- **Convolutional MNIST model on the Neural Engine.** It is more capable, but it
  needs new math in the frozen 1A core (convolution backprop), a new export path,
  and a new ANE feasibility spike: 1×1 convolutions landed on the CPU in 2C. It is
  a larger, separate phase.
- **CoreAI instead of Core ML.** It needs the Metal Toolchain download, which is
  not approved. It changes the engine, not what the lab shows.
- **Watching a longer training live.** The 3D lab already does this. It needs
  only a longer run the owner starts, not a phase.
