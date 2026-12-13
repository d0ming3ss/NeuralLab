# The app on the Neural Engine (Phase 3A, D30)

Model: the MNIST reference run `20261213T191925Z-mnist-reference-abf5bf`
(784-128-64-10), export `144058df…`, package
`sha256:ecd7bbcb…`.

Machine: Mac18,1, macOS 27.2.1. App: Debug build of `apple/NeuralLab`.

## Instruments, app process

`python -m nnlab.export.profile <export> <NeuralLab binary> --app --output
profile-app.json --seconds 6` recorded the app itself. The app was in its
automation mode, classifying validation samples one at a time through the same
`AppModel.run` path the interface uses.

- **Neural Engine instrument:** the program
  `model_CAB80215-…_trace__Op0_AneInference` was loaded (`Load: cached`).
- **Time Profiler, `cpuAndNeuralEngine`:** samples inside prediction:

  | Where | Samples |
  |---|---|
  | ANE client | 200 |
  | CPU compute kernels | **0** |
  | other Core ML glue | 215 |

- **Control, `cpuOnly`, same app:** 22 samples in CPU compute kernels.

Result: `profiled`. All four checks passed.

Most of the app's samples (about 11,100) fall outside prediction: SwiftUI,
trace assembly and the run loop. That is expected for single-sample calls from
an interactive app. This is also why the control has fewer CPU-kernel samples
than the `nnlab-trace` profile, which runs full batches. The badge in the app
reads the `nnlab-trace` record `profile.json` for the same package. The app
record `profile-app.json` is the proof required by D30.

## Traces saved by the app

Both bundles below were saved with Save Trace. Both pass Python's `read_trace`
and `verify_trace` against the NumPy reference model.

| Input | Source | Prediction | Evidence | `verify_trace` |
|---|---|---|---|---|
| drawn "3" | `drawing`, `mnist-com-v1` | 3 | `profiled` | passed |
| validation sample 4 (label 8) | `dataset_sample`, val row 25546 | 2 (wrong) | `profiled` | passed |

The largest differences from NumPy are in the drawn "3" trace:

| Layer | Max error |
|---|---|
| L1 | 0.0045 |
| L2 | 0.0058 |
| L3 | 0.0070 |

All are well inside float16's bounds.

## Throughput through the interface path

These figures come from the automation mode, 2 s each, one sample per call,
with trace assembly included:

| Compute units | Calls | Correct |
|---|---|---|
| `cpuAndNeuralEngine` (`profiled`) | 460 | 447 |
| `cpuOnly` (control, `none`) | 508 | 495 |

That is roughly 4 ms per interaction, mostly spent outside the model. Drawing
feels immediate.

## Reproducing

```bash
cd apple/NeuralLab && xcodebuild -project NeuralLab.xcodeproj -scheme NeuralLab \
  -configuration Debug -derivedDataPath build/DerivedData build && cd -
PYTHONPATH=src python -m nnlab.export.profile <export> \
  apple/NeuralLab/build/DerivedData/Build/Products/Debug/NeuralLab.app/Contents/MacOS/NeuralLab \
  --app --output profile-app.json --seconds 6
```

xctrace can leave an app it launched suspended after recording. The profiler
kills only the processes of that binary that appeared during its own recording.
