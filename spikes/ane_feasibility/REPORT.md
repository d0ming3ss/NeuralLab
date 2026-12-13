# Phase 2C — ANE feasibility spike: report

Date: 2026-12-13 · Machine: Apple M6, macOS 27.2.1, Xcode 27.2 · coremltools 9.0
Status: **finished; awaiting acceptance**. Everything under `spikes/` is feasibility
code, not product code. It is not imported by `src/nnlab`.

## Question

Can the lab's MLP run its layers on the Apple Neural Engine (R2), with intermediate
values exposed for the visual layer (R1), with evidence at level `profiled`, and with
traces that pass `verify_trace`?

## Answer: GO (Core ML path), with three constraints

**Yes.** All three conditions hold for a fixed-batch float16 model built from `linear`
layers:

- Core ML runs every operation of both functions on the Neural Engine. The `predict`
  function returns logits; the `trace` function returns `a0, z1, a1, z2, a2, z3`.
- The Neural Engine compiles and loads the whole function as a single ANE program.
  CPU-side profiling attributes every prediction to the ANE request path, with zero
  CPU-kernel samples.
- The intermediate values come from the ANE run itself and pass `verify_trace`.

The constraints come from measurement, not assumption:

| # | Constraint | Evidence |
|---|---|---|
| C1 | **Batch ≥ 5.** With batch 1–4 Core ML plans every operation on the CPU. The product should use a fixed batch of 8 and pad with zero rows; a single sample is row 0. | MLComputePlan sweep over batch 1–16 and 512; profiled batch 1 → CPU kernels only |
| C2 | **`linear` layout (2-D `(B, C)`), not 1×1 conv.** The `(B, C, 1, 1)` 1×1-conv variant (the mitigation assumed in phase-2a §8) is planned on the CPU at every batch tried (1, 8, 64, 512). | MLComputePlan |
| C3 | **float16 compute.** The float32 model is not supported on the ANE: MLComputePlan lists only the CPU as supported. | MLComputePlan |

The ANE is **not faster** for this tiny MLP. It is the requirement, not an
optimisation: see Latency.

## Method

| Step | Script | What it does |
|---|---|---|
| Export | `export.py OUT` | Builds a deterministic 784-128-64-10 MLP from nnlab (He init, seed 2026, non-zero biases) with the MIL builder. Each variant is one `.mlpackage` with two functions sharing the weights: `predict` and `trace`. Variants: `linear_fp16`, `conv_fp16`, `linear_fp32` (all batch 1) and `linear_fp16_b8`. |
| Plan | `plan.py OUT`, `batch_probe.py OUT` | Reads MLComputePlan per operation (preferred and supported device) for CPU_AND_NE and ALL. Sweeps the batch size. |
| Parity (Python) | `parity.py OUT 500` | `coreml_engine.CoreMLEngine` implements nnlab's `InferenceEngine` on the `trace` function and runs through `InferenceSession`. Every trace is checked with `verify_trace` and compared with the float32 NumPy reference. |
| Native run | `swift/` → `ane-probe` | A Swift tool. Compiles and loads with `.cpuAndNeuralEngine`, prints the MLComputePlan, runs predictions in a loop, and writes outputs for parity. |
| Parity (native) | `swift_parity.py OUT probe.json` | Replays the native outputs into a trace and runs `verify_trace` on every row. |
| Profiling | `profile.py` | `xctrace` with the **Neural Engine** and **Core ML** instruments (ANE hardware intervals), and **Time Profiler** (CPU stacks of the probe, classified by framework). |
| CoreAI | `swift/` → `coreai-probe` | Tries the macOS 27 CoreAI API with `preferredComputeUnitKind: .neuralEngine`. |

Raw results are in `results/`.

## Results

### Planned placement (MLComputePlan, CPU_AND_NE)

| Variant | Preferred device of every op | Supported |
|---|---|---|
| linear_fp16, batch 1–4 | CPU | ANE, CPU |
| **linear_fp16, batch 5, 6, 7, 8, 16, 64, 512** | **ANE**, for both `predict` and `trace` | ANE, CPU |
| conv_fp16, batch 1, 8, 64, 512 | CPU | ANE, CPU |
| linear_fp32, batch 1 | CPU | CPU only |

### Profiled execution (`linear_fp16_b8`, native `ane-probe`)

**Neural Engine instrument** (`ane-hw-intervals`). It records ANE compilation and the load
of `linear_fp16_b8_<uuid>_predict__Op0_AneInference`, or `…_trace__Op0_AneInference` for the
trace function. The whole function is one ANE program (`Op0`). A CPU-only run records no
ANE intervals.

**Time Profiler** (samples of the probe process, 2 s of predictions):

| Configuration | Samples on the ANE request path¹ | Samples in CPU compute kernels² |
|---|---|---|
| b8 `predict`, cpuAndNeuralEngine | **492** | **0** |
| b8 `trace`, cpuAndNeuralEngine | **461** | **0** |
| b8 `predict`, cpuOnly | 0 | 416 |
| b1 `predict`, cpuAndNeuralEngine | 0 | 158 (falls back, as planned) |

¹ The stack contains `_ANEClient doEvaluateDirectWithModel`, `_ANEProgramForEvaluation
processRequest`, `E5RT AneInferenceOperation…` or `ANERequestReceiver::ProgramProcessRequest`.
Its innermost frame is mostly `mach_msg2_trap`: the thread waits for the Neural Engine.
² BNNS/CPU backend frames.

**Limitation of the evidence.** On this system the Neural Engine instrument shows
compile and load intervals but not one interval per request, and the kdebug events
it records do not track the prediction count. Per-request attribution therefore comes
from CPU-side stacks: the request is handed to the ANE client and the CPU waits, and no
CPU kernel runs. Together with the ANE program load and the plan, this is the evidence
the report calls `profiled`. **Your decision:** is this definition of `profiled`
acceptable?

### Parity (500 random pixel-like inputs; `verify_trace` on every trace)

| Variant | verify failures | max abs logit diff vs fp32 ref | class agreement |
|---|---|---|---|
| linear_fp16 (b1, runs on CPU) | 0 | 1.0e-2 | 499/500 |
| conv_fp16 (b1, runs on CPU) | 0 | 1.0e-2 | 499/500 |
| linear_fp32 (b1, CPU) | 0 | 2.8e-6 | 500/500 |
| **linear_fp16_b8 (ANE)** | **0** | **1.9e-3** | **500/500** |
| native Swift, b8 `trace`, 8 rows (ANE) | 0 | 1.1e-3 | 8/8 |

The one disagreement in the CPU float16 rows is a near-tie between the top two logits.
Float16 can flip it; that is expected, and verification still passes.

### Latency (median per call, model already loaded)

| | Python (coremltools) | Native Swift |
|---|---|---|
| NumPy reference, 1 sample | 10.5 µs | — |
| CPU float16, batch 1 | 31 µs | 21 µs |
| CPU only, batch 8 | 34 µs | 27 µs |
| **ANE, batch 8 `predict`** | 153 µs | **110 µs** (≈14 µs per sample) |
| ANE, batch 8 `trace` | — | 138 µs |

Every figure is far below interactive limits (a frame is 16 ms).

### CoreAI (macOS 27)

The API exists: `AIModel(contentsOf:options:)`, `SpecializationOptions(preferredComputeUnitKind:
.neuralEngine)` and `loadFunction(named:)`. It rejects a `.mlpackage` from coremltools 9.0
("malformed: Missing hash file"). Its asset compiler (`aimodelc` in Xcode) reports
"Core AI requires the Metal Toolchain", which is an Xcode component to download. That was
not done, because a download needs your approval. CoreAI also only *prefers* a compute
unit, like Core ML. **Nothing in the GO depends on CoreAI.**

## Findings that change existing code (2B) — need acceptance

1. **ANE input rounding.** The ANE rounds exact float32→float16 ties away from zero;
   NumPy rounds them to even. `verify_trace`'s model-input check required bit equality
   with NumPy's cast, so it rejected 39 of 200 correct ANE traces. The check now accepts
   `a0` when it is representable in the backend precision and within half an ulp of the
   input (only the tie rule may differ). For float32 engines it is still bit-exact.
   - Changed files: `src/nnlab/inference/verify.py`, `docs/inference.md`.
   - New tests, both in `tests/inference/test_inference_mutations.py`:
     - an engine with tie-away rounding passes;
     - an engine off by one float16 ulp fails.
   - Result: 1483 passed.
2. **The float16 worst-case bound is loose.** For L1 of the ANE run the
   `γ_(n+2)(|a||W|+|b|)` bound is 10.7, against an observed error of 1.2e-3. It is still
   a correct guard, but only gross faults are detected at float16. Proposed for 2F:
   - keep the rigorous bound as the pass/fail check;
   - also report the error relative to a probabilistic √n·u estimate as an informational
     tightness metric.

## Proposed decisions for 2D–2F (for acceptance)

- **D24.** ANE export target: float16 ML program, 2-D `linear` layers, fixed batch 8
  with zero-row padding, and two functions (`predict`, `trace`) in one package.
  Each output row depends only on its own input row, so padding does not change the
  real rows; the verification covers this.
- **D25.** Device evidence in the app:
  - every run records `planned`, from MLComputePlan at load time;
  - `profiled` is attached to a model build by a scripted xctrace check, the
    `profile.py` method above, and is stored with the export;
  - a run never claims more than its build's evidence.
- **D26.** CoreAI stays optional. It is revisited only if Core ML regresses, and only
  after you approve the Metal Toolchain download.

## Reproduce

```bash
conda activate nnlab; P=python; OUT=$(mktemp -d)
cd spikes/ane_feasibility
$P export.py $OUT && $P plan.py $OUT && $P parity.py $OUT 500
(cd swift && swift build -c release)
swift/.build/release/ane-probe $OUT/linear_fp16_b8.mlpackage trace 8 cpuAndNeuralEngine 2 $OUT/probe.json
$P swift_parity.py $OUT $OUT/probe.json
$P profile.py $OUT b8ne $OUT/linear_fp16_b8.mlpackage predict 8 cpuAndNeuralEngine 2
```

Profiling exports are large (about 1 GB of XML per Neural Engine recording, deleted
after counting). Each `profile.py` run takes about 1 minute.
