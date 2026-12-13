# MNIST reference model on the Neural Engine (Phase 2F)

The best checkpoint of the reference run ([mnist-reference.md](mnist-reference.md))
was exported to Core ML and run on the Apple Neural Engine from Swift. The test
split was not used.

| | |
|---|---|
| model | `sha256:9bae7c7c76885e39f636c5452e56e415add10a1d2368bc076cd3478b4318a7fb` (784-128-64-10, epoch 5) |
| export | `144058df53e248698afc5c27d5c311be`; package `sha256:ecd7bbcb…fa559` (228 KB, float16 weights); `params.bin` 437,544 bytes |
| machine | Mac18,1 (Apple M6), macOS 27.2.1, coremltools 9.0, Xcode 27.2 |

## Compute plan

MLComputePlan with `cpuAndNeuralEngine` prefers the Neural Engine for every
operation:

- all 7 operations of `predict`;
- all 12 operations of `trace`.

The Swift engine finds the same placement for the merged package's `trace`
function each time it loads it.

## Parity on the 5,000 validation samples

| Check | coremltools (export) | Swift `CoreMLEngine` |
|---|---|---|
| traces (batches of 8) | 625 | 625 |
| `verify_trace` failures | 0 | 0 |
| preprocessing (`pre.1..pre.3`) vs Python | — | bit-identical |
| max \|z3 − NumPy float32\| | 0.0210 | 0.0210 |
| predictions equal to NumPy | 5000 / 5000 | 5000 / 5000 |
| validation accuracy | 0.9714 | 0.9714 |

Largest error-to-bound ratio per stage, where `verify_trace`'s float16 bounds
are 1.0:

| Stage | Ratio |
|---|---|
| L1.linear | 0.00036 |
| L2.linear | 0.0057 |
| L3.linear | 0.012 |
| softmax | 1.9e-6 |

Every Swift trace was read by the Python `read_trace` (strict, byte-canonical)
and passed `verify_trace` against the float32 model.

## Instruments (D25: `profiled`)

`python -m nnlab.export.profile` recorded `nnlab-trace bench` (the Swift engine
calling `trace` on full batches for 3 s):

- **Neural Engine instrument:** the program
  `model_2A832818-…_trace__Op0_AneInference` is compiled and loaded on the Neural
  Engine.
- **Time Profiler, `cpuAndNeuralEngine`:** samples inside prediction fall as
  follows:

  | Where | Samples |
  |---|---|
  | ANE client (`_ANEClient`, …) | 511 |
  | CPU compute kernels | **0** |
  | other Core ML glue (input/output copies) | 662 |

- **Control, `cpuOnly`, same build:** 338 samples in CPU compute kernels. The
  classifier does see CPU execution when it happens.

All four checks passed. Every trace the Swift engine writes for this build on
this machine records `device_evidence.level = "profiled"`.

## Latency

These are the medians of one batch-8 call of `trace`, measured by
`nnlab-trace bench`:

| Compute units | Median |
|---|---|
| `cpuAndNeuralEngine` (Neural Engine) | 131 µs |
| `cpuOnly` (control) | 42 µs |

For a model this small, dispatching to the Neural Engine costs more than the
CPU needs for the whole computation. The Neural Engine path is used because the
project requires the layers to run there (R2), not for speed. With trace
assembly and bundle writing included, the Swift command line processes all 5,000
validation samples in about 1 s.

## Reproducing

```bash
PYTHONPATH=src python -m nnlab.export experiments/runs/20261213T191925Z-mnist-reference-abf5bf
cd apple/NNLabCore && swift build -c release && cd -
PYTHONPATH=src python -m nnlab.export.profile <export> apple/NNLabCore/.build/release/nnlab-trace
apple/NNLabCore/.build/release/nnlab-trace run <export> val_images.u8 28 28 <out> val_labels.u8
```

A new export is a new build, with a new package digest, so it needs a new
profile.
