# The macOS app (Phase 3A)

`apple/NeuralLab` is a SwiftUI app for macOS 15+ (Swift 6, Apple frameworks
only, D27). It sits on top of the local package `apple/NNLabCore`. It reads
run directories, exports and trace bundles from disk (D28), and runs the
exported model on the Neural Engine through `CoreMLEngine`.

![Inference lab: a drawn digit, every preprocessing stage and the output](images/app-draw.jpg)

## Building and running

```bash
cd apple/NeuralLab
xcodebuild -project NeuralLab.xcodeproj -scheme NeuralLab -configuration Debug \
  -derivedDataPath build/DerivedData build
open build/DerivedData/Build/Products/Debug/NeuralLab.app --args \
  -runsFolder "$PWD/../../experiments/runs"
```

Notes:

- The project is ad-hoc signed and arm64 only.
- Choose Runs Folder… (⇧⌘O) stores the folder in the app's defaults. You don't
  need `-runsFolder` after the first time.
- `-AppleLanguages "(pl)"` starts the app in Polish.

The app needs an export, with validation samples, of a trained run:

```bash
PYTHONPATH=src python -m nnlab.export experiments/runs/<run_id>
PYTHONPATH=src python -m nnlab.export.samples experiments/runs/<run_id>/exports/<export_id>  # older exports only
```

## Screens

- **Library** (sidebar): each run shows its architecture, state, best epoch,
  `val_loss` and test accuracy (from `manifest.json` and `test_evaluation.json`).
  Each export shows:
  - its parity counts;
  - its evidence level;
  - the command to run when an export or its samples are missing.
- **Header**: the evidence badge. "Runs on the Neural Engine" appears only at
  `profiled` (D22, D25). `planned` and `requested` are labelled as such.
- **Inference lab**: three input modes.
  - **Draw**: a 28×28 digit rasterised with `mnist-com-v1` (D31). The drawing is
    scaled so the strokes fit a 20×20 box and shifted by whole pixels so their
    centre of mass is at (14, 14). The strokes, canvas size and parameters are
    recorded in `input.source` (`kind: "drawing"`).
  - **Validation**: the export's validation samples. You can step through them,
    pick one at random, or jump to the next one the model gets wrong. The test
    split is never shown.
  - **Trace file**: opens any trace bundle (⌘O), from Python or from the app.
    Nothing is recomputed.
- **Pipeline**: each recorded stage (`input`, `pre.1…`, `a0`) is drawn from the
  trace's own tensor. Only the grey scale (min to max of the image) is chosen for
  display.
- **Output**: prediction, probability chart, and the trace's top-3 ranking with
  probabilities and logits.
- **Footer**: trace id, engine, compute units, and the model, preprocessing and
  postprocessing times. Save Trace writes the bundle to `<run>/traces/<trace_id>/`.

![Validation sample the model gets wrong](images/app-validation-error.jpg)

## Localisation (D32)

English base strings are kept in `NeuralLab/Localizable.xcstrings` with a full
Polish localisation. To check for missing translations:

```bash
xcodebuild -exportLocalizations -project NeuralLab.xcodeproj \
  -localizationPath build/loc -exportLanguage pl
```

![Polish user interface](images/app-draw-pl.jpg)

## The app on the Neural Engine (D30)

Running `nnlab-trace` on the ANE is not enough. The app process itself is
recorded:

```bash
PYTHONPATH=src python -m nnlab.export.profile <export> \
  apple/NeuralLab/build/DerivedData/Build/Products/Debug/NeuralLab.app/Contents/MacOS/NeuralLab \
  --app --output profile-app.json --seconds 6
```

With `--app`, the profiler launches the app in its automation mode:

```
-automationExport <export> -automationBench <s> -automationUnits <units>
```

In this mode the app loads the export and classifies validation samples through
the same `AppModel.run` path the interface uses. It then prints a JSON line and
quits. The checks are those of `profile.json`:

- this build's `trace` program is loaded on the ANE;
- samples in the ANE client;
- no samples in CPU kernels;
- a `cpuOnly` control that does show CPU kernels.

The result is written to `profile-app.json` next to `profile.json`. Results:
[results/app-ane.md](results/app-ane.md).

## Code

| Where | What |
|---|---|
| `NNLabCore/Drawing.swift` | `DigitRasterizer` (`mnist-com-v1`), `centerOfMass` |
| `NNLabCore/Library.swift` | `Library.scan`, `RunSummary`, `ExportSummary`, `ValidationSamples` (strict reader of `samples.json` + `samples.u8`) |
| `NeuralLab/AppModel.swift` | `@Observable` state, the engine (loaded off the main thread), inference, trace saving, automation |
| `NeuralLab/*View.swift` | SwiftUI views; they display trace values and do not compute model values |

The logic lives in `NNLabCore` and is covered by its unit tests
(`DrawingTests`, `LibraryTests`).
