# The macOS app (Phases 3A–4C)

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

- **Network** (3B; Inference / Network / Replay / Compare switch in the header): one sample of the trace
  drawn as the whole network.
  - `a0` is shown as an image.
  - Each layer's `z` (before ReLU) and `a` (after) are shown as grids in the
    trace's own neuron order, followed by the logits and the softmax.
  - Colours are scaled per block: blue negative, orange positive, black to
    yellow for activations.
  - Clicking a neuron selects it. Its 16 largest incoming contributions are then
    drawn as lines, with width set by |contribution| and colour by sign.
- **Neuron inspector** (3B), for the selected neuron:
  - `z` and `a` (observed) and the bias (parameter);
  - the residual `Σ contributions + b − z`, labelled derived: rounding only, or
    float16 rounding for a Neural Engine trace;
  - incoming weights and contributions as images (28×28 for the first layer,
    otherwise the network's grid);
  - the 8 largest contributions with input value, weight and contribution,
    labelled *derived*;
  - the neuron's `z` and `a` over the last 40 inferences of the session.

![Network view in the app window: a drawn 3, neuron 43 of layer 1 selected](images/app-network-window.jpg)

![Inspector for neuron 26 of layer 2, selected through its a2 cell](images/app-inspector-window.jpg)

The full inspector, rendered offscreen at 900 points:

![Network view and inspector for neuron 37 of layer 1](images/app-network-l1.jpg)

![Output neuron 2 of a misclassified sample (label 8, prediction 2)](images/app-network-output.jpg)

The first two images are window screenshots. The others, and
`app-network-pl.jpg`, were rendered by the app itself with
`ImageRenderer` (see *Offscreen rendering* below). The yellow bar in place of the
"Clear selection" button is how controls appear in an offscreen render.

- **Replay** (3C): steps through the trace's stage list in the recorded order
  (`input`, `pre.1…3`, `model.input`, `L1.linear` … `post.argmax`). You can play it
  (0.9 s per stage), step with ←/→, start/stop with space, or click a stage.
  - On the network, the stage's input blocks are outlined dashed cyan and its
    output blocks solid green; the other blocks are dimmed.
  - The stage card shows kind, layer, note and `duration_ns` when one was
    recorded (only the preprocessing steps have one). Every input and output
    tensor is shown with its dtype, shape and range. Parameters are marked as
    not stored in the trace, unavailable tensors with their reason.
  - The model still ran in a single call; the replay only steps through the
    values that call recorded. Nothing is recomputed.

![Replay of a misclassified sample at L1.linear: a0 in, z1 out](images/app-replay.jpg)

![Replay in Polish at L1.relu](images/app-replay-pl.jpg)

- **Compare** (3C): `verify_trace` for the trace on screen next to a second trace
  of the same input.
  - The second trace is found in `<run>/traces`: a trace of the same model whose
    raw input row equals this one's, preferring `numpy-reference`. You can also
    pick one with Choose Reference…. If there is none, the view shows the
    `python -m nnlab.infer` command that writes it.
  - For each stage: pass/fail, max error, bound and ratio for the trace on screen,
    the ratio of the reference, and a log-scale bar of both ratios.
  - The last column is the largest |difference| between the two traces' outputs
    of that stage (`a0`, `z1`, `a1`, …, `probabilities`, `prediction`).
  - Below the table, the top three probabilities of each trace.

![Compare: Neural Engine float16 against the NumPy reference for sample 4](images/app-compare.jpg)

For validation sample 4, the ratios in the window are exactly what
`nnlab.inference.verify.verify_trace` gives for the same traces. NumPy reference:
1.2e-3, 5.0e-3, 1.3e-2 for `L1`–`L3.linear` and 1.7e-2 for softmax. Neural
Engine: 2.0e-4, 2.5e-3, 4.2e-3. The float16 bound is 2¹³ times wider, so the
Neural Engine uses a smaller share of its bound although its errors are larger.

### Verification in Swift

`NNLabCore.verifyTrace` is a port of `verify_trace`. It checks the same stages with
the same rules:

- `model.input`: `a0` equals the input cast to the backend precision, or is
  correctly rounded to it (½ ulp).
- `L*.linear`: `|z − (a·W + b)| ≤ γ(fan_in+2)·(|a|·|W| + |b|)`.
- `L*.relu`: exact.
- `post.softmax`: 32u, and a row-sum bound of C·4u.
- `post.argmax`: prediction and a stable ranking.

Float16 rounding (`floatToHalf`, ties to even) is portable code. On arm64 it is
tested against `Float16` for every half value and 200,000 random floats. The
fixtures' `verify.json` comes from `make_verify.py`, and `VerifyTests` checks it.
`tests/export` runs `nnlab-trace verify` on float16 traces from the Neural Engine
and on float32 NumPy traces, and compares the result with Python's.

### Derived values

`NNLabCore.neuronContributions` equals `nnlab.inference.derived.neuron_contributions`
bit for bit:

```
contribution[i] = a(l-1)[s, i] · Wl[i, j]   (float32, or float64 for float64 traces)
residual = Σ contribution (float64, NumPy pairwise) + bl[j] − z_l[s, j]
```

The fixtures in `Tests/NNLabCoreTests/Fixtures/derived/` come from
`make_derived.py`. They use a 200-140-9-3 model, so fan-ins below 8, up to 128
and above 128 exercise every branch of NumPy's pairwise summation. The
contributions need the parameters of the trace's model. For a trace file made
with another model, the inspector shows only the observed values.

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

## Training lab (3D)

Each run in the sidebar has a **Training history** row. It shows the run's
`events.jsonl`, and it follows the file while `nnlab.train` writes it. The lab is
read-only. Python and the app share files only, no IPC (D28).

- **Header:** run name, architecture, optimizer and learning rate, batch size,
  the epochs planned at the start, and the dataset sizes (from `run_started`).
  - A status badge: Completed, Early stopped, Interrupted, Aborted or Failed, from
    the last session's terminal event.
  - While the last session has no terminal event: "Training · last record N s ago"
    if the file grew in the last 15 s. Otherwise it says there is no terminal event:
    the run is still going elsewhere, or the session ended without one (a crash).
  - The app does not take the run's lock to find out, so it cannot disturb a
    running trainer.
  - The progress of the open epoch uses the last logged batch.
- **Charts:**
  - Loss (on a log scale when every value is positive) and accuracy over the epoch
    axis.
  - Each logged batch sits at `epoch − 1 + batch/num_batches`, the training mean at
    its epoch, and validation at its epoch (epoch 0 is before training).
  - Lines are drawn per session, so a resumed session does not join the earlier one.
  - The best epoch and each resume are marked.
- **Epochs table:** training and validation loss and accuracy, ★ where validation
  improved, bad rounds, duration and samples/s. The early-stopping decision is shown
  below it.
- **Sessions and checkpoints:** each session with how it started (or the epoch and
  checkpoint it resumed from) and how it ended. The last 12 checkpoints are listed
  with kind, epoch, path and size.

![Training lab following events.jsonl as it grows (a recorded log appended line by line)](images/app-training-live.jpg)

![A run resumed from epoch 6 (Polish)](images/app-training-sessions-pl.jpg)

### Reading events.jsonl

`NNLabCore.readEvents` ports `nnlab.training.events.read_events`, with every rule:

- the envelope keys, schema 1, `run_id` and `time` formats (a real date), and
  `session`, `seq` and `elapsed_s`;
- each event type's payload keys and value checks, and `accuracy = correct / samples`;
- the 32-level nesting limit and the user-path guard on strings;
- the order rules of `check_order`.

A bad line fails the read at its line number.

`tests/training/test_swift_event_reader.py` runs `nnlab-trace events` on 97
hand-written logs and 400 seeded random mutations of a log that has every event
type. It checks that Swift and Python accept the same logs and fail at the same
lines.

`EventLogFollower` reads only the bytes appended since the last poll (every 0.5 s,
off the main thread) and validates each newly completed line.

- A record without its newline yet is held back as pending. The view shows its size.
- If the file is replaced, as an event-log recovery does, or if it shrinks, it is
  read again from the start.
- After an invalid line nothing more is read, and the view says where it stopped:

![An invalid line stops the reader](images/app-training-invalid.jpg)

New run directories appear in the sidebar without a reload: the runs folder is
listed every 2 s.

The screenshots were taken on a copy of the runs in a temporary folder. For the
live one, the recorded MNIST log was appended to an empty `events.jsonl` one
record at a time, each record in two writes. No training ran for them.

A real run, started with `python -m nnlab.train --config configs/synthetic_smoke.json`
while the app was open, appeared in the sidebar on its own. The run took 0.3 s, so
it had finished before the lab was opened. The lab shows its 48 events, best epoch 6
and val_loss 0.4600, as the console printed:

![A smoke run trained while the app was open](images/app-training-real.jpg)

## Learning view (4C)

The **Learning** row of a run opens its training-step traces
(`python -m nnlab.steptrace record`, see [learning.md](learning.md)). The row shows
how many the run has; with none, the view prints the command that writes one. The
view is read-only. Every value is either the trace's own (*observed*) or computed
from it and labelled *derived*.

- **Header:** the trace (source and step range), step back/forward (epoch, batch,
  global step), and a badge with the float64 verification of the whole trace
  (NNLabCore, the Swift port of `nnlab.learning.verify`). The trace is shown at
  once and verified in the background.
- **Step overview:**
  - loss before the step (observed) and after it on the same batch (derived),
    batch accuracy, Adam's timestep;
  - gradient flow: `‖dp‖` of every parameter on a log axis, optionally next to the
    same step position of another trace (`init` against `latest` shows the
    gradients shrink by about 10× as the model trains);
  - the loss of every step's batch before and after its step;
  - a table of `‖dp‖`, `‖Δp‖`, `‖Δp‖/‖dp‖` (how Adam rescales the gradient) and
    `‖Δp‖/‖p‖`;
  - the step's checks grouped by stage (forward, loss, backprop, gradcheck,
    optimizer, update, loss after), with the largest error as a fraction of its
    bound.
- **Batch:** every sample as a 28×28 image, with label, prediction (argmax of
  `Z_L`), per-sample loss, and its share of the selected neuron's gradient. The
  images are training rows (D39); the test split is never shown.
- **Neuron:** pick a layer and a neuron (the squares are `|db_j|` of the layer).
  - Incoming weights before the step, `dW[:, j]`, Adam's `m` and `v` after the
    step and the update `ΔW[:, j]` as images (28×28 for layer 1). Blue is
    negative, red positive, on a symmetric scale per image.
  - The neuron's error `D[s, j]` for each sample. Their sum is `db_j`.
  - **Contributions add up:** sample `s` adds `c_s = A[s, :]·D[s, j]` to the
    gradient. The view sums the `c_s` in float64 and checks the sum against the
    observed `dW[:, j]` within `γ(N+2)·Σ|c_s|` (`NNLabCore.neuronGradient`).
  - The ten samples with the largest `|share|`, `share = ⟨c_s, dW[:, j]⟩ /
    ‖dW[:, j]‖²` (the shares sum to 1), with their inputs and contributions on one
    colour scale.
  - With more than one step: `‖dW[:, j]‖` and `‖ΔW[:, j]‖` through the steps.

The styling uses Liquid Glass on macOS 26 and later (`glassEffect`,
`GlassEffectContainer`, `.glass` button styles) for the controls layer: the trace
picker, the step stepper, metric pills and the verification badge. Content stays
on plain cards. On macOS 15 the same views fall back to materials.

![Step 1 of the init trace, gradients compared with the epoch-10 trace](images/app-learning-overview.jpg)

What the screenshots show (MNIST reference run, 784-128-64-10, Adam lr 0.001,
batch 128):

- At the initial weights the network predicts 0 for 114 of the 128 samples of the
  first batch (20 correct, loss 2.976). One step lowers the loss of that batch to
  2.157. After 8 steps the batches are 64/128 correct (loss 1.439 → 1.307 for the
  eighth). At epoch 11 they are 125–128/128.

![The first batch: almost every prediction is 0](images/app-learning-batch.jpg)

- Adam's first step is `−lr·sign(g)` (with `m̂ = g`, `v̂ = g²`): the update image
  of a layer-1 neuron is two colours, and its largest value is the learning rate,
  0.001. The gradient itself has the shape of the digits that drove it.

![Neuron 0 of layer 1 at step 1](images/app-learning-neuron.jpg)

![The samples that made up this gradient](images/app-learning-contributions.jpg)

![Neuron view in Polish](images/app-learning-neuron-pl.jpg)

## Offscreen rendering

When no window can be captured (for example while the screen is locked),
automation mode renders the views to a PNG:

```
NeuralLab -automationExport <export> -automationRender <png> \
  [-automationSample <i>] [-automationNeuron <layer>:<neuron>] [-automationMode network|lab]
```

It classifies up to 12 earlier samples so the history has content. It then
classifies sample `i`, selects the neuron and renders the view at 900 points
wide. The input comes from the validation samples, with the same code path as
the user interface.

## Code

| Where | What |
|---|---|
| `NNLabCore/Drawing.swift` | `DigitRasterizer` (`mnist-com-v1`), `centerOfMass` |
| `NNLabCore/Derived.swift` | `neuronContributions`, `Contributions.ranked`, `layerValues` |
| `NNLabCore/Verify.swift` | `verifyTrace` (port of `verify_trace`), `floatToHalf`, `compareTraces` |
| `NNLabCore/Events.swift` | `readEvents` (port of `read_events`), `checkOrder`, `EventLogFollower` |
| `NNLabCore/TrainingHistory.swift` | sessions, logged batches, epochs, validations, checkpoints, outcome |
| `NNLabCore/Library.swift` | `Library.scan`, `RunSummary` (with its step traces), `ExportSummary`, `ValidationSamples` (strict reader of `samples.json` + `samples.u8`) |
| `NNLabCore/Learning.swift` | `StepTraceSummary` (listing), `parameterStats`, `batchPredictions`, `neuronGradient` (per-sample contributions and their sum check) |
| `NeuralLab/AppModel.swift` | `@Observable` state, the engine (loaded off the main thread), inference, trace saving, automation |
| `NeuralLab/LearningView.swift` | Learning view (4C): trace session, header, step overview, batch, neuron; Liquid Glass helpers |
| `NeuralLab/TrainingLabView.swift` | `TrainingMonitor` (polling), header and status, charts, epoch table, sessions, checkpoints |
| `NeuralLab/ReplayView.swift` | step replay: controls, stage list, stage card |
| `NeuralLab/CompareView.swift` | reference lookup, verification table, ratio bars |
| `NeuralLab/NetworkView.swift` | network canvas (layout, hit testing, connections), neuron inspector, contribution table, history chart |
| `NeuralLab/*View.swift` | SwiftUI views; they display trace values and do not compute model values |

The logic lives in `NNLabCore` and is covered by its unit tests
(`DrawingTests`, `LibraryTests`, `DerivedTests`, `VerifyTests`, `EventsTests`).
