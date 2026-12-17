# NNLabCore

The Swift side of Neural Network Lab (macOS 15+, Swift 6):

- InferenceTrace v1 bundles, read strictly and written byte-compatibly with
  `nnlab.inference.bundle`;
- model exports from `python -m nnlab.export`, verified on opening;
- `CoreMLEngine`, which runs an export's `trace` function on the Apple Neural
  Engine and records every layer's real values as a trace, with device evidence;
- `neuronContributions` (derived per-input contributions, bit-identical to
  `nnlab.inference.derived`);
- `DigitRasterizer` (`mnist-com-v1`) for drawn digits, and `Library`, which
  scans run folders and reads an export's validation samples. Both are used by
  the app in `apple/NeuralLab`;
- training-step traces (Phase 4B): `StepTraceBundle`, a strict reader equal to
  `nnlab.learning.bundle`, and `verifyStepTrace`, the float64 checks of
  `nnlab.learning.verify` with the same verdicts;
- what the app's Learning view shows (Phase 4C): `StepTraceSummary`,
  `parameterStats`, `batchPredictions`, `neuronGradient`.

```bash
swift build -c release
swift test
.build/release/nnlab-trace read <bundle>...
.build/release/nnlab-trace run <export> <images.u8> <height> <width> <out> [labels.u8]
.build/release/nnlab-trace bench <export> <seconds> [cpuAndNeuralEngine|cpuOnly]
.build/release/nnlab-trace verify <export> <bundle>...
.build/release/nnlab-trace events <events.jsonl>...
.build/release/nnlab-trace step-verify <step trace bundle>...
```

See [docs/export.md](../../docs/export.md). The test fixtures are regenerated
with `Tests/NNLabCoreTests/Fixtures/make_fixtures.py`, the derived-value
fixtures with `make_derived.py`, and the training-step trace fixtures with
`make_steptrace.py` ([docs/learning.md](../../docs/learning.md)).
