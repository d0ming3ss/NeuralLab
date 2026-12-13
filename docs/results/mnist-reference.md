# MNIST reference run (Phase 2E)

Run `20261213T191925Z-mnist-reference-abf5bf`, started by the owner on
2026-12-13 with `configs/mnist_reference.json`:

- model: 784-128-64-10, float32;
- optimizer: Adam 1e-3, batch 128, 10 epochs, seed 2026;
- environment: NumPy 2.4.6 (Accelerate), Apple M6.

The run directory is git-ignored; its identifiers are listed here so the model
can be matched.

| | |
|---|---|
| config hash | `sha256:dfb4fa2f1e560ac6bf0c665fac959dd79ff9b7c4d1494b6e37fddc4106f57c28` |
| dataset fingerprint | `sha256:db8246ae9d3d2111af0ff7d24dc474cba3cf02dd4b931a55d114bb52db9ca440` (55 000 / 5 000 / 10 000) |
| normalization (train only) | mean 0.13067414, std 0.30813218 |
| selected model | `best`, epoch 5 (lowest validation loss 0.09717), model id `sha256:9bae7c7c…` |
| training time | about 0.15 s per epoch |

## Training

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---|---|---|---|---|
| 0 (baseline) | — | — | 3.0523 | 0.1084 |
| 1 | 0.2951 | 0.9098 | 0.1523 | 0.9564 |
| 2 | 0.1159 | 0.9649 | 0.1226 | 0.9652 |
| 3 | 0.0805 | 0.9753 | 0.1062 | 0.9692 |
| 4 | 0.0601 | 0.9810 | 0.1102 | 0.9694 |
| **5** | 0.0486 | 0.9842 | **0.0972** | 0.9714 |
| 6 | 0.0381 | 0.9880 | 0.1002 | 0.9748 |
| 7 | 0.0308 | 0.9900 | 0.1039 | 0.9748 |
| 8 | 0.0275 | 0.9910 | 0.1032 | 0.9736 |
| 9 | 0.0219 | 0.9930 | 0.1022 | 0.9746 |
| 10 | 0.0181 | 0.9940 | 0.1198 | 0.9714 |

After epoch 5 the validation loss rises while the training loss keeps falling,
a sign of overfitting. Selection by validation loss keeps epoch 5.

## Checks after training

**Run integrity**
- The run status is `completed`.
- `events.jsonl` holds 147 events with contiguous sequence numbers.
- Both checkpoints read back: `best` at epoch 5 and `latest` at epoch 10, with
  the dataset fingerprint of the run.
- No private path appears in the manifest or the events.

**Traces from raw pixels**
- The trace from `nnlab.infer` (val[0], label 2, predicted 2) passes `verify_trace`.
- All 5 000 validation samples were run from raw pixels through the recorded
  preprocessing and the reference engine:
  - `verify_trace` reports no failures;
  - `a0` equals the training rows bit for bit;
  - accuracy is **0.9714**, the value the trainer reported for epoch 5.
- The largest error/bound ratio is 5.3e-2 for the linear stages and 1.3e-1 for
  softmax.

**Test set**, measured once for the selected model, after training and not used
for selection (`test_evaluation.json` in the run directory):

- accuracy **0.9733** (267 errors out of 10 000); `verify_trace` reports no failures;
- per class (0–9): 0.982 0.988 0.961 0.981 0.960 0.964 0.986 0.979 0.962 0.967;
- most frequent confusions (true → predicted): 4→9 (19), 8→3 (14), 5→3 (12).
