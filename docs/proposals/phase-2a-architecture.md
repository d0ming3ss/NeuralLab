# Phase 2A — Architecture proposal: inference engine and `InferenceTrace`

Status: **accepted by the owner on 2026-12-13 (D18–D23).** Stage 2B is
implemented as described in [../inference.md](../inference.md), with one
deviation recorded in §5 (step mode). Requirements R1/R2 added the same day.
Date: 2026-12-13.

Evidence levels used below:
- **[source]** read in the current source tree;
- **[runtime]** observed by running code on this machine;
- **[SDK]** read in the installed macOS 27.2 SDK headers / Swift interfaces;
- **[assumption]** not verified; to be settled by a named stage.

---

## 1. Objective

Define the contracts that turn the Phase 1 training infrastructure into an
engine whose inference can be inspected value by value, before any MNIST data,
Core ML code or GUI exists:

1. the model lifecycle (trained checkpoint → inference model → accelerated model);
2. the inference lifecycle (input → stages → trace);
3. `InferenceTrace` v1: the backend-independent record of one real execution;
4. how tensors are stored and transported, and how much memory traces may use;
5. how backends that cannot expose a value say so;
6. where Core ML / Core AI and the Neural Engine fit, and what counts as evidence.

**Owner requirements (2026-12-13), treated as acceptance criteria of the
programme, not preferences:**
- **R1 — the visual layer works:** a native macOS app shows real traces of the
  MNIST model (network overview, layer/neuron inspector, inference lab).
- **R2 — the network runs on the ANE:** the model's layers (linear + ReLU, all
  three layers) execute on the Neural Engine in the app, established at evidence
  level `profiled` (§7). Post-model steps (softmax, argmax, ranking) may run on
  the CPU and are labelled so. If a public API makes R2 impossible for some
  operation, that is reported with the profiling evidence, not hidden.

## 2. Findings from the current code

| Finding | Level | Consequence |
|---|---|---|
| `MLP._propagate(x)` already returns every layer input `A0..A(L-1)` and every pre-activation `Z1..ZL` in one pass; `forward`, `logits`, `predict` all use it. | [source] | A trace can expose exactly the arrays the training forward pass computes — no second implementation of the math. It is private, so exposing it needs a decision (D18). |
| `MLP.__init__` requires an `rng` and always draws He-initialized weights. | [source] | Building an inference model from stored weights currently means "initialize randomly, then overwrite". A clean constructor needs a decision (D18). |
| Checkpoints hold `model.W1 … model.bL` plus optimizer arrays, metadata with `run_id`, `trajectory_hash`, dataset fingerprint, `backend` description; `read_checkpoint` validates everything and never unpickles. | [source] | Checkpoints are a sufficient and already-validated source for inference models. No new model file format is needed before Core ML. |
| Only `backends/numpy_backend.py` imports `nnlab.numpy_nn`; `nnlab.training` / `nnlab.data` may not import it (`tests/test_boundaries.py`). | [source] | The reference inference engine belongs in `nnlab/backends/`, keeping "only backends import the math core" true. |
| Event schema v1 is strict and versioned; payloads reject private paths. | [source] | Traces follow the same discipline (strict reader, versioned, no private paths) but are a separate format: an event log is a stream, a trace is a document with large binary payloads. |
| Xcode 27.2, Swift 6.4.2, macOS SDK 27.2 installed; `coremltools` is **not** installed in `nnlab`. | [runtime] | Swift side is ready; Python-side Core ML conversion needs an environment change (approval). |
| Core ML: `MLComputeUnits.cpuAndNeuralEngine` (macOS 13+); `MLComputePlan` reports per-operation *preferred* and *supported* devices plus estimated cost (macOS 14.4+); multi-function models via `MLModelConfiguration.functionName` (macOS 15+). | [SDK] | ANE can be requested and a pre-execution placement *plan* read; neither is proof of execution. |
| CoreAI.framework (macOS 27): `AIModel`, `InferenceFunction` via `loadFunction(named:)`, `SpecializationOptions(preferredComputeUnitKind: .neuralEngine)`, `allowedComputeUnitKinds`, `ComputeUnitKind {cpu, gpu, neuralEngine}`. | [SDK] | A second, newer path with an explicit *preferred* (not exclusive) compute unit. Its model format, toolchain and introspection are unknown → feasibility in Phase 2C. |

## 3. Proposed architecture

```mermaid
flowchart LR
    subgraph Python engine (nnlab)
      CK[checkpoints/best.npz] -->|read_checkpoint| MS[ModelSnapshot<br/>read-only params, model_id]
      MS --> RE[ReferenceEngine<br/>backends/numpy_reference.py]
      MS -->|Phase 2C spike, 2F export| EX[Core ML / Core AI export<br/>+ parity report]
      IN[InputSpec<br/>sample / drawing / file] --> PP[Preprocessor<br/>recorded steps]
      PP --> SES[InferenceSession]
      RE --> SES
      SES --> TR[InferenceTrace v1]
      TR -->|write_trace| TB[(trace bundle<br/>trace.json + tensors.bin)]
    end
    subgraph macOS app (Phase 3)
      TB -->|mmap, strict reader| UI[SwiftUI views]
      EX --> CMR[Core ML / Core AI runtime<br/>in-process, ANE preferred]
      CMR -->|same schema| TR2[InferenceTrace v1<br/>backend=coreml]
      TR2 --> UI
    end
    TR -. parity tests .- TR2
```

Principles:
- **One math implementation.** Reference traces come from the same `MLP` code
  that trains; the inference layer never re-implements a layer.
- **The trace records, the UI renders.** Everything the UI shows as a model value
  comes from a trace tensor; the UI computes nothing it presents as a model result.
- **Accelerated inference runs natively.** Core ML / Core AI are Swift/ObjC
  frameworks; the app calls them in-process (no Python on the hot path). Python
  owns conversion, the reference, and parity testing. Both produce the same schema.
- **Unavailable is a first-class value.** A backend that cannot expose a tensor
  records it as unavailable with a reason; nothing is filled in.

### 3.1 Packages and import boundaries

```
nnlab/inference/            NEW. trace schema, model snapshot, session, serialization.
                            imports: stdlib, numpy, nnlab.inference,
                            nnlab.training.checkpoint (read API only), nnlab.data
                            never: numpy_nn, backends, trainer, runs, train.py
nnlab/backends/numpy_reference.py   NEW. ReferenceEngine: the only inference code
                            that imports nnlab.numpy_nn
nnlab/infer.py              NEW. CLI: produce a trace from a run directory (no training)
```

`tests/test_boundaries.py` is extended with the `nnlab.inference` rule; the
existing rules stay unchanged.

## 4. Model lifecycle

```
trained run ─► checkpoints/{best,latest}.npz
           ─► load_model(run_dir, kind="best")      validates via read_checkpoint
           ─► ModelSnapshot                          immutable, inference-only
                 model_id     = sha256(canonical spec + per-array sha256)
                 spec         = layer sizes, activations ("relu" hidden, none on output), dtype
                 params       = read-only W1..bL (optimizer arrays dropped)
                 provenance   = run_id, checkpoint kind, epoch, trajectory_hash,
                                dataset fingerprint, preprocessing spec
           ─► (Phase 2F) export → .mlpackage / Core AI asset
                 manifest     = source model_id, converter + versions, precision,
                                functions, parity report vs ReferenceEngine
```

- `model_id` identifies *weights + architecture*, independent of file names, so a
  trace from Swift/Core ML and a trace from Python can be matched to the same model.
- Parameters are referenced by `model_id` and name in traces, never copied per trace.
- No separate "inference model file" is introduced now; checkpoints are the source.
  The accelerated export is the first new artifact (spike 2C, production 2F).

## 5. Inference lifecycle

```
session = InferenceSession(model_snapshot, engine)
plan    = session.plan(input)          stages known up front (input, preprocess…, L1.linear,
                                       L1.relu, …, L3.linear=logits, softmax, argmax)
trace   = session.run(input)           Instant: all stages now
   or     for stage in session.steps(input): ...   Step-by-step: each stage is executed
                                       when requested (reference engine only)
```

Stages for the MLP (L = 3):

| Stage id | Kind | Output tensor | Origin |
|---|---|---|---|
| `input` | input | `x.raw` (e.g. 28×28 uint8 for MNIST) | observed |
| `pre.*` | preprocess | one tensor per step (scale, normalize, flatten) → `a0` (N, 784) | observed |
| `L1.linear` | linear | `z1` = a0·W1 + b1 | observed |
| `L1.relu` | relu | `a1` | observed |
| `L2.linear` / `L2.relu` | | `z2`, `a2` | observed |
| `L3.linear` | linear (logits) | `z3` = logits | observed |
| `post.softmax` | postprocess | `p` probabilities | observed (computed by the engine, marked post-model) |
| `post.argmax` | postprocess | predicted class, ranking | observed |

**Inference modes (product requirement 4.2) mapped honestly:**
- *Instant* — `run()`; the UI shows the finished trace.
- *Step-by-step* — reference engine: each `steps()` iteration really executes that
  stage. Core ML/Core AI execute the graph as a whole, so step-by-step for them is
  a **replay** of a completed trace and is labelled "replay".
  **As implemented in 2B (deviation):** input and preprocessing stages execute one
  at a time, but the model executes in one pass (`MLP.forward_trace`, the only
  accepted D18 API) when its first stage is requested, and its stages are then
  revealed in order; the trace says so (`backend.model_pass = "single"`, a note
  on each model stage). Executing layer by layer would need a per-layer method in
  the frozen core — a separate decision if wanted.
- *Animated* — always a replay of a completed trace, timed for readability; the
  animation sequence is the trace's stage order and every animated value is a
  trace value. Execution timing is shown separately and never implied by the
  animation speed.

## 6. `InferenceTrace` v1

### 6.1 Content

```
InferenceTrace
  schema            "nnlab-inference-trace", version 1
  trace_id          random UUID
  created           UTC timestamp
  model             model_id, spec, provenance (§4)
  backend           name ("numpy-reference" | "coreml" | "coreai"), versions,
                    precision (float32 | float16 …), function name (accelerated),
                    requested compute units, device_evidence (§7)
  input             source: {kind: dataset_sample, split, index, label}
                            | {kind: drawing} | {kind: file, sha256}  (never a path)
                    preprocessing: ordered steps with parameters
  stages[]          id, kind, layer index, input tensor ids, output tensor ids,
                    duration_ns (or null + reason)
  tensors{}         id → TensorRecord
  output            logits id, probabilities id, predicted class, top-k ranking
  completeness      expected tensor ids, and per id its availability
```

```
TensorRecord
  id, role          input | preprocessed | pre_activation | activation | logits
                    | probabilities | parameter | derived
  shape, dtype      exact, e.g. (1, 128) float32
  availability      observed   – produced by the executing backend in this run
                    parameter  – model weights/biases, referenced via model_id
                    derived    – computed after the run from observed values by a
                                 named formula (e.g. per-input contributions
                                 a0[i]·W1[i,j]); never mixed up with observed
                    unavailable – the backend did not expose it; `reason` required,
                                 no data
  storage           blob offset + byte length (little-endian, C order) | none
  sha256            of the stored bytes
  summary           min, max, mean, count > 0 (convenience; recomputable from data)
```

Rules:
- Values are stored as the raw bytes the backend produced. The UI may round for
  display; the stored data is never rounded (handover §14.9).
- `unavailable` tensors have no data. The reader rejects a trace that stores data
  for them or omits data for `observed`/`derived`.
- `derived` tensors are produced on demand (e.g. when the user opens one neuron),
  with the residual against the observed value recorded
  (Σ contributions + b − z, which is non-zero only by float rounding).
- Labels on a trace describe the model's real output only; interpretation text is
  the UI's and is never written into a trace.

### 6.2 Storage and transport

A **trace bundle** is a directory (or, later, one framed message):

```
<trace_id>/
  trace.json     canonical JSON (sorted keys, ASCII), strict schema, no private paths
  tensors.bin    all tensor data, each tensor 64-byte aligned, little-endian, C order
```

- Swift can memory-map `tensors.bin` (`Data(contentsOf:options:.alwaysMapped)`)
  and read tensors without copying; Python reads it with `np.frombuffer`.
- The same header + blob layout can be sent over a socket or XPC later
  (`u64 header length | header | blob`) — the IPC choice stays in Phase 3A.
- Reading is strict like checkpoints: no pickle, hashes verified, shapes and
  dtypes checked, schema version required.

### 6.3 Memory policy

| Item | Size (784-128-64-10, float32) | Policy |
|---|---|---|
| Parameters | 109,386 values ≈ 427 KB | once per `ModelSnapshot`, shared read-only, never in a trace |
| One-sample trace (all observed tensors) | ≈ 1,200 values ≈ 5 KB (+ 784 B raw image) | kept in memory; session keeps the last 256 traces (LRU), configurable |
| Contributions for one neuron in L1 | 784 values ≈ 3 KB | derived on demand, not stored by default |
| Contributions for all of L1 | 100,352 values ≈ 392 KB per sample | never precomputed by default |
| Batch trace | N × 5 KB | v1 allows N ≥ 1 but caps a trace at 64 MB (≈ 13k samples) and refuses beyond it |

Traces are small for this model; the caps exist so the contract does not change
when models grow.

## 7. Neural Engine: placement evidence

`device_evidence.level`, in increasing strength:

| Level | Meaning | Source |
|---|---|---|
| `none` | CPU NumPy reference | — |
| `requested` | the backend was configured to prefer ANE | `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`, or CoreAI `SpecializationOptions(preferredComputeUnitKind: .neuralEngine)` |
| `planned` | per-operation preferred/supported device reported **before** execution | `MLComputePlan` (estimate; not proof) |
| `profiled` | execution on ANE observed in a profiling capture of this session | Instruments / `xctrace` Core ML & Neural Engine instruments — feasibility of automating this is open (§9) |

Rules: the UI states the level verbatim; "runs on the Neural Engine" may only be
shown at `profiled`, and "partially" when only some operations were observed
there. Loading a model never raises the level above `requested`.

## 8. Core ML / Core AI and intermediate values

Accelerated backends return only declared outputs. Candidate approach for real
intermediate values (to be verified in the Phase 2C spike, not assumed):

1. **Two functions in one model** (Core ML multi-function, macOS 15+; CoreAI
   `loadFunction(named:)`): `predict` → logits only; `trace` → z1, a1, z2, a2, z3
   as outputs, same weights. A trace records which function produced it. Values
   from `trace` are real Core ML outputs, but the `predict` function's compiled
   graph may differ, so its intermediates stay `unavailable`.
2. **Per-layer submodels** (fallback): one model per layer, chained; each
   intermediate is a genuine model output; costs extra dispatches.
3. Never: filling accelerated-trace intermediates from the NumPy reference. A
   side-by-side view may show both traces, each labelled with its backend.

Precision: ANE computes in float16 [assumption to verify]. Parity against the
float32 reference uses explicit tolerances per precision and reports the max
abs/rel error per tensor; agreement of the predicted class is reported separately.

A 109k-parameter MLP is tiny; dispatch overhead may dominate and the ANE may not
beat the CPU on latency. R2 is about *where* the network executes, not about
speed; no speed claim is made without measurement.

Risk to R2: the runtime may decide a tiny graph is cheaper on the CPU even with
`.cpuAndNeuralEngine`. Mitigations to test in the spike, in order: the CoreAI
`neuralEngine` preference; shapes the ANE handles well (e.g. linear layers
expressed as 1×1 convolutions on a `(1, C, 1, 1)` layout, float16 weights); a
fixed batch size. Each is accepted only if profiling shows ANE execution and
parity with the reference holds.

## 9. Unresolved platform constraints

1. Whether extra outputs (function `trace`) change ANE placement or precision
   compared with `predict` — measure with `MLComputePlan` and profiling.
2. Whether ANE placement can be captured automatically (`xcrun xctrace record`
   with Core ML / Neural Engine instruments) or only manually in Instruments.
3. CoreAI (macOS 27): model format, conversion toolchain, whether it offers
   placement introspection comparable to `MLComputePlan`; Core ML vs CoreAI
   choice is made after a spike.
4. `coremltools` compatibility with Python 3.11 / NumPy 2.4 / macOS 27 (and
   building the MLP directly with the MIL builder from NumPy weights, without
   PyTorch). Requires installing a package (approval).
5. float16 tolerances that are tight enough to catch wrong conversions yet stable.
6. Python ↔ Swift transport (files vs socket vs XPC) — Phase 3A, informed by §6.2.

## 10. Testing strategy

| Area | Tests |
|---|---|
| Fidelity | trace `z3` is bit-identical to `MLP.logits(x)` and to the backend's evaluation logits; every `z_l`, `a_l` bit-identical to the arrays of the training forward pass for the same input |
| Independent check | float64 recomputation of each `z_l = a_(l-1)·W_l + b_l` agrees within a float32-derived tolerance (catches wiring errors the bit-identity test would share) |
| Invariants | `a_l == max(z_l, 0)` exactly; softmax rows sum to 1 within tolerance; argmax(p) == argmax(z3) == `MLP.predict`; ranking is a permutation |
| Mutation | injected faults (wrong layer order, bias omitted, transposed W, softmax over wrong axis, stale input) must fail the suite |
| Isolation | running a trace changes no parameter, no global RNG state, no checkpoint file; trace arrays are read-only |
| Availability | an engine stub with missing tensors produces `unavailable` records with reasons; the writer and reader reject data for unavailable tensors and missing data for observed ones |
| Serialization | write/read round trip bit-exact; corrupted bytes, wrong hash, wrong shape, unknown key, wrong version, pickled payloads → errors; no absolute paths in `trace.json` |
| Identity | `model_id` deterministic, changes with any weight bit or spec change, equal for `best.npz` read twice |
| Boundaries | `nnlab.inference` import rules; `numpy_nn` imported only from `backends/` |
| Step mode | `steps()` yields stages in order; stopping midway yields a partial trace marked incomplete, never a filled one |
| Later (2C, 2F) | Core ML vs reference parity per tensor and per precision; device-evidence level never exceeds what was established |

All of this runs on existing synthetic checkpoints (tests create tiny runs), so
no dataset download is needed to build and test the trace.

## 11. Proposed Phase 2 order

Changed from the handover: the trace comes **before** MNIST (no download needed,
gives the app a real contract early), and the ANE spike comes **early**, because
R2 is the largest technical risk and its answer may shape the trace and export.

| Stage | Content | Needs approval for |
|---|---|---|
| **2B** | `InferenceTrace` v1, `ModelSnapshot`, `ReferenceEngine`, trace bundle I/O, `nnlab.infer` CLI, `docs/inference.md`, tests (§10). Synthetic checkpoints only. | D18 (core change) |
| **2C** | ANE feasibility spike (R2): export a 784-128-64-10 MLP (random or synthetic weights — the question is placement, not accuracy) to Core ML and, if possible, CoreAI; run it from a small Swift command-line tool with ANE preferred; read `MLComputePlan`; capture an Instruments/`xctrace` profile; measure float16 parity vs reference; try the `trace` function for intermediates. Result: a report and a go/no-go for the export design. | installing `coremltools` |
| **2D** | MNIST pipeline: verified files, checksums, deterministic stratified 55k/5k/10k split, preprocessing metadata in the trace. | dataset download |
| **2E** | Reference MNIST training config (Adam 1e-3, batch 128, 10 epochs, 784-128-64-10) — run launched by the owner. | the training run |
| **2F** | Production export of the trained model + parity report; Swift `NNLabCore` package: trace reader and the ANE inference backend producing `InferenceTrace` v1. | — |
| **3A…** | SwiftUI app (R1): Network overview, Layer/Neuron inspector, Inference lab (instant / step replay / animated), Training lab reading `events.jsonl`. | start of Phase 3 |

2C is labelled `feasibility`: its code lives in a separate `spikes/` folder and
is not a product contract until accepted.

## 12. Decisions requested

| ID | Decision | Recommendation |
|---|---|---|
| D18 | Add two non-caching methods to the frozen Phase 1A `MLP`: `forward_trace(x)` returning the existing `_propagate` arrays (`A0..A(L-1)`, `Z1..ZL`), and `MLP.from_params(params, dtype)` building a model from validated arrays without random initialization. | Accept — avoids a second math implementation and the "init then overwrite" pattern; same pattern as D1. |
| D19 | `InferenceTrace` v1 as specified in §6 (availability classes, bundle = canonical JSON + aligned binary blob, strict reader). | Accept. |
| D20 | Phase 2 order of §11 (trace before MNIST; ANE spike right after the trace; Swift work starts with the ANE backend and trace reader). | Accept. |
| D21 | Accelerated inference runs natively in the app; Python owns conversion, reference and parity. | Accept. |
| D22 | Device-evidence levels of §7 and the UI wording rule. | Accept. |
| D23 | PyTorch backend is out of scope for Phase 2 (not needed for Core ML export from NumPy weights); README/pyproject wording is updated in 2B to describe the macOS lab instead of "later PyTorch". | Accept. |

## 13. Explicitly not part of Phase 2A / 2B

MNIST download or training, Core ML/CoreAI code, package installation, any
Swift/SwiftUI code, IPC, changes to the training, checkpoint or event contracts,
changes to the signal-handling scope, commits or pushes without approval.

## 14. Addendum — Phase 2C outcome (accepted 2026-12-13)

The ANE feasibility spike (`spikes/ane_feasibility/REPORT.md`) ended with **GO** for
the Core ML path. It overrides the assumption in §8 that a 1×1 conv on `(1,C,1,1)` helps
ANE placement: measured, that layout and batch sizes 1–4 run on the CPU. Accepted by the
owner:

| # | Decision |
|---|---|
| D24 | ANE export target: float16 ML program, 2-D `linear` layers, fixed batch 8 with zero-row padding (a single sample is row 0), two functions `predict` and `trace` in one package. |
| D25 | Device evidence: every run records `planned` (MLComputePlan at load). `profiled` belongs to a model build, established by a scripted xctrace check: an ANE program load in the Neural Engine instrument, plus Time Profiler stacks of predictions on the ANE request path with zero CPU-kernel samples. Instruments shows no per-request ANE interval on macOS 27.2, so evidence is CPU-side attribution. A run never claims more than its build's evidence. |
| D26 | CoreAI stays optional. It needs the Metal Toolchain download, which is not approved; revisit only if Core ML regresses. |

Also accepted: `verify_trace` checks the model input against the backend precision.
The ANE rounds exact float32→float16 ties away from zero, so a correctly rounded `a0`
passes; a float32 engine is still checked bit-exactly.
