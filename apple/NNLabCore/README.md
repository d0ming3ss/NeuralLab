# NNLabCore

The Swift side of Neural Network Lab (macOS 15+, Swift 6):

- InferenceTrace v1 bundles, read strictly and written byte-compatibly with
  `nnlab.inference.bundle`;
- model exports from `python -m nnlab.export`, verified on opening;
- `CoreMLEngine`, which runs an export's `trace` function on the Apple Neural
  Engine and records every layer's real values as a trace, with device evidence.

```bash
swift build -c release
swift test
.build/release/nnlab-trace read <bundle>...
.build/release/nnlab-trace run <export> <images.u8> <height> <width> <out> [labels.u8]
.build/release/nnlab-trace bench <export> <seconds> [cpuAndNeuralEngine|cpuOnly]
```

See [docs/export.md](../../docs/export.md). The test fixtures are regenerated
with `Tests/NNLabCoreTests/Fixtures/make_fixtures.py`.
