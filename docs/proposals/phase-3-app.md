# Phase 3 — Proposal: the Neural Network Lab app

Status: **accepted by the owner on 2026-12-13 (D27–D32).** Stage 3A is in progress.

## 1. Objective

A native macOS SwiftUI app shows what the trained network actually computes. It
meets the two hard requirements:

- **R1:** a working visual layer, driven only by real trace values.
- **R2:** the network's layers run on the Neural Engine inside the app, with
  `profiled` evidence (D25).

The app is built on `NNLabCore` (Phase 2F). It runs inference in-process on the
Neural Engine (D21). Python stays the reference, the exporter and the trainer.

## 2. Principles (unchanged from 2A)

- **The trace records, the UI renders.** Every value shown as a model value
  comes from a trace tensor. Anything else is labelled as one of:
  - *derived*, e.g. per-input contributions to a neuron, computed from observed
    activations and the parameters;
  - *parameter*, i.e. a weight or bias.
- **Device evidence is shown verbatim** (D22):
  - "Runs on the Neural Engine" appears only at `profiled`.
  - `planned` is shown as "planned for the Neural Engine (not profiled)".
  - `requested` and `none` are shown as what they are.
- **Nothing is filled in.** A missing export, profile or data file is shown as
  missing, with the command that produces it.
- **The app never trains and never downloads.** It shows the command for the
  owner to run.

## 3. Architecture

```mermaid
flowchart LR
  subgraph Python [Python, run by the owner]
    T[nnlab.train] --> R[(run dir: events.jsonl,<br/>checkpoints, exports/)]
    E[nnlab.export + profile] --> R
  end
  subgraph App [macOS app, in-process]
    R -->|read-only files| L[Library<br/>runs, exports, traces]
    L --> C[NNLabCore<br/>CoreMLEngine on ANE]
    C -->|InferenceTrace v1| V[SwiftUI views]
    L -->|events.jsonl tail| V
    V -->|save| TB[(trace bundles<br/>run/traces/)]
  end
```

- **Transport (D28):** files only. The app reads run directories and exports and
  follows `events.jsonl` while a training run writes it. It writes trace bundles
  next to Python's. There is no IPC and no Python process from the app in
  Phase 3. The 2A framing (`u64 length | header | blob`) stays available if live
  IPC is ever needed.
- **Code layout:**

  | Path | Contents |
  |---|---|
  | `apple/NNLabCore` | Phase 2F, extended with the pure logic below |
  | `apple/NNLabCore/Sources/NNLabCore/{Drawing,MNIST,Derived,Events}.swift` | new, all unit-tested |
  | `apple/NeuralLab/` | Xcode project; app target with SwiftUI views and view models only |

  The new NNLabCore files cover:
  - **Drawing:** strokes to a 28×28 uint8 image, MNIST-style;
  - **MNIST:** reading the IDX `.gz` files (gzip header plus raw DEFLATE through
    Apple's Compression framework, with sizes and hashes checked as in Python);
  - **Derived:** per-neuron contributions, equal to `nnlab.inference.derived`;
  - **Events:** a strict `events.jsonl` reader with tailing.
- **Dependencies:** Apple frameworks only (SwiftUI, Charts, Core ML,
  Compression, CryptoKit). No third-party packages, no XcodeGen, no downloads.

## 4. Screens

1. **Library (sidebar).** Pick the repository's `experiments/runs` folder.
   - Each run shows:
     - its manifest;
     - best epoch, validation and test metrics;
     - its exports, each with parity and evidence level, and whether its
       profile matches this Mac and this macOS version.
   - Missing items show the exact command, e.g.
     `python -m nnlab.export <run>`.
2. **Inference lab.** The input is one of:
   - a drawn digit, with live inference throttled to the display rate;
   - a validation sample from the local MNIST files;
   - an opened trace bundle.

   The view shows:
   - the raw input;
   - every preprocessing step as an image (`input`, `pre.1..3`, `a0` as the
     float16 program saw it);
   - the probabilities and ranking;
   - the backend and its evidence badge.
3. **Network view.** 784 → 128 → 64 → 10:
   - neurons coloured by their real activations, from the trace;
   - selected connections drawn by weight × activation;
   - pre-activation and activation shown side by side per layer
     (`z` before ReLU, `a` after).
4. **Neuron inspector.** For one selected neuron:
   - its `z` and `a`;
   - its bias and incoming weights (for L1 as a 28×28 image);
   - its largest contributions, labelled *derived*;
   - its value over the last N inputs.
5. **Step replay.** Walks the trace's stages in order (input → preprocessing →
   L1.linear → … → argmax), highlighting each stage's inputs and outputs, with
   optional animation. It is labelled as a replay of a single pass, because the
   model runs in one pass (2B note).
6. **Compare.** Two traces of the same input side by side: NumPy reference
   (from Python) and Neural Engine (from the app). Per-stage differences are
   shown against `verify_trace`'s bounds, so the float16 effect is visible.
7. **Training lab.** Charts of loss and accuracy per epoch and per logged batch
   from `events.jsonl`, updating live while `nnlab.train` runs; checkpoints and
   early-stopping decisions are listed. It is read-only.

Drawn digits are not MNIST samples. The drawing is centred and scaled the way
MNIST digits were (20×20 box by bounding box, then 28×28 centred on the centre
of mass). This step builds the *input* and is recorded in the trace's
`input.source`:

```
{"kind": "drawing", "canvas": …, "centering": "mnist-com-v1"}
```

Accuracy on drawings is expected to be lower than on MNIST. The app does not
hide that.

## 5. Stages and acceptance

| Stage | Contents | Accepted when |
|---|---|---|
| **3A** | Xcode project and app shell; library; inference lab with drawing and validation samples; evidence badge; trace saving; **R2 check of the app itself** (`xctrace` of the app process making predictions: ANE program load, ANE client samples, 0 CPU-kernel samples) | the app builds with `xcodebuild`, launches, classifies drawings and validation samples; saved traces pass Python `read_trace` + `verify_trace`; the app's own profile passes |
| **3B** | network view and neuron inspector; derived contributions (Swift equals Python on fixtures) | views show only trace, parameter or labelled derived values; unit tests pass |
| **3C** | step replay with animation; compare view (reference vs ANE trace) | replay follows the trace's stage list exactly; the compare view reproduces `verify_trace` ratios |
| **3D** | training lab with live `events.jsonl` | live charts during a run the owner starts; strict reader rejects malformed events |

Each stage ends with:

- screenshots of the running app, taken by me through computer use, which asks
  for your permission once;
- tests for all logic;
- docs;
- a stop for your acceptance and commit approval.

## 6. Risks

- **Xcode project without a GUI step.** I write a minimal project that uses
  folder-synchronised groups, built and tested with `xcodebuild`. If that proves
  brittle, the fallback is a SwiftPM executable plus a script that assembles and
  ad-hoc signs the `.app`.
- **First Neural Engine load takes hundreds of ms** (compile and ANE load). The
  app loads the model at startup asynchronously and shows a status until it is
  ready.
- **Live drawing:** about 0.13 ms on the Neural Engine plus about 1 ms for trace
  assembly per inference, which is ample at 60 Hz. Traces are kept in memory
  (last 256) and written to disk only on Save.
- **File access:** the app is not sandboxed (a local lab tool, ad-hoc signed).
  It reads the folder you choose and writes only trace bundles inside it.
- **Profile mismatch:** after a new export or macOS update, the badge drops to
  `planned` until `nnlab.export.profile` is re-run. The app shows that command.

## 7. Decisions requested

| ID | Decision | Recommendation |
|---|---|---|
| D27 | The app is an Xcode project `apple/NeuralLab` (macOS 15+, Swift 6, SwiftUI, Apple frameworks only) on top of the local package `NNLabCore`; reusable logic lives in `NNLabCore` with unit tests. | Accept |
| D28 | Python ↔ app transport is files only (run directories, exports, trace bundles, `events.jsonl` tailing); no IPC in Phase 3. | Accept |
| D29 | Stage order 3A → 3B → 3C → 3D as in §5, each with its own acceptance and commit. | Accept |
| D30 | R2 inside the app is proven by profiling the app process itself in 3A, not only the `nnlab-trace` binary. | Accept |
| D31 | Drawn input uses the MNIST-style centring `mnist-com-v1`, recorded in `input.source`; it is input construction, not preprocessing. | Accept |
| D32 | UI language: English base strings in a String Catalog, with a Polish localization added in 3A. | Accept, or choose one language |

## 8. Not part of Phase 3

- Training, exporting or downloading from the app.
- Other models or datasets.
- CoreAI (D26).
- iOS.
- Notarisation or distribution.
- Changes to InferenceTrace v1 or the checkpoint and event contracts. A needed
  change would come back as its own proposal.
