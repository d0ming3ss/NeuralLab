# Training infrastructure (Phase 1B)

This document records how the training infrastructure works, as implemented.
It covers synthetic data and, since Phase 2D, MNIST ([MNIST](#mnist-datamnistpy-phase-2d)).
Inference is described in [inference.md](inference.md). Core ML / Neural Engine
inference in the product, IPC and the SwiftUI application are **not
implemented** (see [Not implemented](#not-implemented)).

The module docstrings are the detailed reference; this page connects them.

## Architecture

```
 configs/*.json ──► python -m nnlab.train (nnlab/train.py)
                      ├─ RunConfig            training/config.py      strict JSON, hashes
                      ├─ build_dataset        data/                   synthetic data or MNIST, splits, fingerprint
                      ├─ create_backend       backends/               NumpyBackend (MLP + SGD/Adam)
                      ├─ RunDirectory         training/runs.py        run directory, manifest, lock
                      └─ Trainer.fit          training/trainer.py     epochs, validation, stop/rollback
                            ├─ ModelSelector     training/early_stopping.py
                            ├─ CheckpointWriter  training/checkpoint.py   atomic .npz, latest + best
                            └─ event sinks       events.jsonl · manifest · console progress
```

Import boundaries (`tests/test_boundaries.py`): `nnlab.data` imports only the
standard library, NumPy and itself; `nnlab.training` additionally imports
`nnlab.data`, and never `nnlab.numpy_nn`, `nnlab.backends` or a deep learning
framework. Only `backends/numpy_backend.py` (and, since Phase 2B, the inference
engine `backends/numpy_reference.py`) imports `nnlab.numpy_nn`. The
entry point `nnlab/train.py` is the one place that joins them.

| Component | Owns | Never does |
|---|---|---|
| Backend | forward, loss, backward, update, finiteness checks, evaluation mode, state | loops, files, events |
| Data pipeline | generation, stratified split, read-only arrays, per-epoch order, fingerprint | anything about models |
| Trainer | epoch loop, validation, metrics, model selection, *when* to checkpoint, stop/rollback, events | numerics, the test split, files |
| Checkpoint module | file format, atomic writes, strict reading, resume compatibility | deciding when to save |
| Run directory | layout, manifest, lock, event-log recovery | training |
| Entry point | arguments, signals, output, owning and closing sinks | a second training loop |

## Configuration (`RunConfig`)

JSON only, read strictly: unknown, duplicate or missing keys, wrong types and
NaN/Infinity are errors. Values are validated and normalized on construction;
nothing is changed silently afterwards. `schema_version` (currently 1) is
required in files.

| Field | Default | Meaning |
|---|---|---|
| `schema_version` | required | configuration schema, must be 1 |
| `seed` | required | root of the `init` and `shuffle` streams |
| `data_seed` | `seed` | root of the `data` and `split` streams |
| `run_name` | null | part of the run id: 1–64 of `A-Za-z0-9._-` |
| `backend` | `"numpy"` | the only backend so far |
| `data.kind` | required | `gaussian_blobs`, `spirals` (2-D) or `mnist` |
| `data.num_samples`, `num_features`, `num_classes` | required (synthetic); fixed 70000 / 784 / 10 (mnist) | sizes |
| `data.noise` | required (synthetic); omitted (mnist) | Gaussian noise standard deviation |
| `data.separation` | required for blobs, omitted otherwise | minimum distance between class centres |
| `data.split_fractions` | `[0.7, 0.15, 0.15]`; fixed 55000/5000/10000 for mnist | train, val, test; must sum to 1 |
| `data.dtype`, `model.dtype` | `float32` | `float32` or `float64` |
| `model.layer_sizes` | required | input size … output size, matching the data |
| `optimizer.name`, `learning_rate` | required | `sgd` or `adam` |
| `optimizer.beta1/beta2/eps` | Adam: 0.9 / 0.999 / 1e-8 | must be omitted for SGD |
| `training.epochs`, `batch_size` | required | |
| `training.eval_batch_size` | 1024 | validation batch size (results do not depend on it beyond float rounding) |
| `training.shuffle`, `drop_last` | true, false | per-epoch order and the partial last batch |
| `training.validate_every` | 1 | validate every n epochs; the last epoch is always validated |
| `training.validate_before_training` | true | epoch-0 baseline, never used for selection |
| `training.log_every_n_batches` | 1 | `batch_completed` event frequency (last batch always) |
| `early_stopping.monitor` | `val_loss` | or `val_accuracy` |
| `early_stopping.patience` | null (off) | validation rounds without improvement |
| `early_stopping.min_delta` | 0.0 | absolute improvement required |
| `checkpoint.enabled`, `save_latest`, `save_best` | true | what is written |
| `checkpoint.root_dir` | `experiments/runs` | where run directories are created (relative to the working directory) |

Hashes (SHA-256 over canonical JSON, "sha256:…"):
- `config_hash`: the whole configuration.
- `trajectory_hash`: everything except `training.epochs`,
  `training.log_every_n_batches`, `run_name` and `checkpoint.root_dir`.
  Resuming requires it to be equal.
- The dataset fingerprint is separate: it hashes the generated data itself.

## Data

Generators (`data/synthetic.py`) draw only from the given generator and give
balanced classes. `build_dataset` splits with a stratified largest-remainder
method (`data/dataset.py`): every class is in every split, splits partition
the samples. Arrays are read-only. The fingerprint hashes the provenance
(settings, generator version, split algorithm, seeds of the data streams) and
the bytes of every split. Changing what a generator draws requires raising
`GENERATOR_VERSIONS`.

Random streams (`training/seeding.py`, scheme `seedseq-spawnkey-v1`): `data`,
`split` (rooted in `data_seed`), `init`, `shuffle` (rooted in `seed`). The
shuffle generator of epoch e depends only on (seed, e), so a resumed run
visits batches in exactly the uninterrupted order without storing generator
state.

`fit()` receives only the train and validation splits: the test split is never
evaluated by training.

### MNIST (`data/mnist.py`, Phase 2D)

`{"kind": "mnist"}` needs no other data setting (only `dtype` is a choice; the
fixed sizes may be written out, as saved configurations do, but not changed).

- **Files.** The four original gzip files, from `data/mnist/raw` (git-ignored)
  or `--data-dir DIR`. Each is checked by size and SHA-256 before use; the IDX
  reader checks every header field and the exact length. `python -m
  nnlab.fetch_mnist [--dir DIR]` downloads them over HTTPS from the mirror used
  by torchvision, verifies them before renaming them into place and never
  overwrites a file that does not verify. The published MD5 checksums are
  recorded too.
- **Rows.** Official training images are source rows 0–59 999, official test
  images 60 000–69 999.
- **Split** (`mnist-official-test-stratified-val-v1`): test is the official test
  set in its original order; val is 5 000 training rows, stratified by class
  (largest remainder, ties to the smaller class) and chosen with the `split`
  stream; train is the other 55 000. The `data` stream is not used.
- **Preprocessing**, recorded in the dataset provenance and replayed as trace
  stages by `nnlab.inference`: flatten to 784, cast to `dtype` and multiply by
  1/255, normalize with scalar mean and std **fitted on the train split only**,
  computed exactly from integer pixel sums. Training data and inference `a0` are
  bit-identical (tested).
- **Fingerprint** as for synthetic data; the provenance holds the file
  checksums, split, statistics and seeds, never a path. Checkpoints record the
  MNIST pipeline version (1) and its split algorithm in the fields used for the
  generator version and split algorithm of synthetic data.
- Missing or unverified files: `nnlab.train` exits 3, `nnlab.infer` exits 3.

Tests use small synthetic files in the same format (`tests/mnist_fixture.py`);
tests marked for the real files run only when they have been downloaded.

## Backend contract (`training/backend.py`)

`train_step(x, y) -> StepResult` (mean loss), `eval_mode()` context,
`eval_batch(x, y) -> EvalResult` (loss sum), `state_dict() -> BackendState`,
`load_state_dict(state)` (validates completely, then copies in), `describe()`,
`learning_rate`. A failed update (non-finite parameters or optimizer state,
interrupted step) blocks the backend: it refuses to train, evaluate or export
state until a valid state is loaded, so corrupted state is never checkpointed.
`NumpyBackend` checks logits, loss and gradients before the update, and every
parameter and Adam moment after it (Correction B). During `eval_mode()`
parameters and optimizer arrays are read-only.

## Lifecycle (`training/trainer.py`)

```
[run_started] or (resume) [run_resumed]
epoch-0 validation (new runs, if enabled)       [validation_completed]
for each epoch:
    snapshot backend state (rollback point)
    [epoch_started] batches in shuffle(seed, epoch) order   [batch_completed]
    [epoch_completed]
    validate if epoch % validate_every == 0 or last epoch   [validation_completed]
    checkpoints: best (if improved), then latest            [checkpoint_saved]
    early stopping?                                          [early_stopping_triggered]
    stop requested? (boundary 2)
[training_completed]
```

### Metrics and validation

Training metrics are running, sample-weighted averages over the epoch's
batches, measured while the weights change; they are not a clean pass over the
training set. Validation metrics are sample-weighted over the validation split
in stored order, with the model in evaluation mode (nothing changes).

### Early stopping and model selection

Selection is always on; stopping only with `patience`. The first validated
value is an improvement; afterwards `value < best − min_delta` (loss) or
`value > best + min_delta` (accuracy). A tie is not an improvement, so the
earliest best epoch is kept. Patience counts validation rounds. The epoch-0
baseline never takes part.

### Stopping and interruption (`StopToken`)

- A stop requested between batches: the partial epoch is discarded and the
  backend restored from the epoch's snapshot, verified bit for bit
  (Correction A). Status `interrupted`, resumable from `latest`.
- A stop after a completed epoch: nothing is rolled back.
- `KeyboardInterrupt` anywhere (an abort): no rollback is attempted or
  claimed; nothing is saved for the epoch in progress.
- Any other error: `training_failed`, `TrainingFailed` raised; nothing more is
  saved.

Checkpoints exist only at completed epoch boundaries. No checkpoint ever
represents a partial epoch, and reading one checks that every recorded epoch
is complete.

## Events (`training/events.py`)

One JSON object per event: `schema` (1), `run_id`, `session`, `seq`, `time`
(UTC, ms), `elapsed_s`, `type`, `data`. Types: `run_started`, `run_resumed`,
`epoch_started`, `batch_completed`, `validation_completed`, `epoch_completed`,
`checkpoint_saved`, `early_stopping_triggered`, `training_completed`,
`training_interrupted`, `training_failed`. Payload keys are fixed per type and
validated on write and read. `seq` increases over the whole run; every resume
starts a new `session` that opens with `run_resumed`. Payloads hold no
absolute or user-specific paths.

`events.jsonl` is append-only, one canonical JSON line per event, and is the
authoritative record of what happened. Each record is handed to the OS before
`write` returns (it survives a process crash, not necessarily a power loss:
no fsync). Reading is strict: any malformed or truncated line fails the read.

### An unfinished last record

The newline is each record's commit marker. A crash can leave only an
unterminated last record. It is recoverable only when positively identified
(`runs.inspect_event_log`): all earlier lines valid and ordered; the tail
has no newline, is ASCII, starts like a canonical record (`{"data":{`) and
is a syntactically valid prefix of JSON; at least one committed event
precedes it. Everything else — a bad middle line, an empty line, a
terminated malformed line, any other tail — stays a hard error.

Recovery is explicit (`--recover-event-log`, or `runs.recover_event_log`):
1. the original file is preserved as
   `events.jsonl.damaged-<first 16 hex of its SHA-256>` (an existing copy must
   be identical);
2. `events.jsonl` is atomically replaced by its committed prefix, byte for byte;
3. the next session continues `seq` from the last committed event. The crashed
   session has no terminal event; none is invented.

The recovery is recorded in the manifest (`sessions[].event_log_recovery`).
The strict reader is unchanged.

## Checkpoints (`training/checkpoint.py`)

One uncompressed `.npz` per checkpoint: the backend state arrays (`model.*`,
`optimizer.<m|v>.*`) and `__meta__` (canonical JSON as `uint8`): format and
version, kind, run id, status, configuration (root_dir redacted if private),
`config_hash`, `trajectory_hash`, seeds, batch ordering, dataset fingerprint,
sizes and provenance versions, environment, backend description and state
metadata (Adam `t`), progress (counters, baseline, full history, selector) and
a SHA-256 per array plus one over the metadata. Read with
`allow_pickle=False`; only numeric dtypes; everything finite; the run's story
must be consistent (selection replayed from the history, complete epochs,
counters, status). The hashes detect corruption, not tampering.

`latest.npz` is the most recent completed epoch; `best.npz` the best epoch by
model selection. `best` is written before `latest`.

### Atomic writes

Temporary file in the same directory (`mkstemp`: unpredictable name, exclusive,
0600) → write → `F_FULLFSYNC` on macOS (fallback `fsync` if refused) → close →
read back and validate → `os.replace` → sync the directory. Any failure before
the replace removes the temporary file and leaves the previous file untouched.
A killed process can leave a `.<name>.tmp-*` file; it is reported, never
deleted automatically. The manifest uses the same procedure.

Limits: the read-back goes through the OS cache; plain `fsync` may leave data
in a drive's volatile cache; if the directory cannot be synced
(`WriteReport.directory_sync is None`) the rename may be lost on power failure
(then the old or the new file survives, never a mixture). Network and FUSE
file systems may weaken all of this.

## Resuming

Only at completed epoch boundaries. `check_resume` (no side effects) requires:
the same run id, equal `trajectory_hash`, the same dataset fingerprint and
sizes, the same backend description and parameter shapes, a run that has not
stopped early, a larger `training.epochs` than completed epochs, and a history
an uninterrupted run with the new `epochs` would also have produced (below).
Everything is checked before the backend is touched; the backend validates the
state again before copying it in; the result is verified bit for bit.

### Extending a run and `validate_every`

The last configured epoch is always validated. If a shorter run's last epoch
E was off the `validate_every` schedule, a longer uninterrupted run would not
have validated E, so its history, model selection and early stopping could
differ although the parameters are identical. Such an extension is rejected
(`ResumeMismatchError`, "epoch(s) [E] were validated only because …"). It is
accepted when E is a multiple of `validate_every` (always with
`validate_every = 1`). To keep a run extensible, choose `epochs` as a multiple
of `validate_every`. Ordinary resumes after an interruption are unaffected.

### Environment differences

The checkpoint records Python, NumPy, OS, machine, BLAS/LAPACK (from NumPy's
build configuration, not the library loaded at run time) and the BLAS thread
variables. On resume every difference is listed (CLI output, manifest session
`environment_differences`, `FitResult.resume`) and an
`EnvironmentChangedWarning` is raised. A bit-identical continuation is expected
only when there is no difference; even then it is not proven for the loaded
BLAS library. Differences are warnings; the incompatibilities above are errors.

In the same environment a run trained for N epochs and a run trained for k,
saved, resumed in a new process and trained to N end with bit-identical
parameters, Adam state, history (apart from durations) and model selection
(tests: `tests/training/test_resume.py`, `tests/cli/test_train_cli.py`).

## Run directory and manifest (`training/runs.py`)

```
<checkpoint.root_dir>/<run_id>/          run_id = <UTC yyyymmddThhmmssZ>-<run_name|run>-<6 hex>
    manifest.json
    events.jsonl
    checkpoints/latest.npz
    checkpoints/best.npz
    .lock                                advisory lock while a process uses the run
    events.jsonl.damaged-<hash>          only after an explicit event-log recovery
```

A run directory is never reused. The manifest (`nnlab-run-manifest`, schema 1)
is a summary: run id, created/updated, status, the configuration of the latest
session (root_dir redacted if private) with its hashes, seeds, dataset
fingerprint, sizes and provenance, backend description, environment at
creation, references to `latest`/`best` with their epochs,
`last_checkpoint_epoch`, `epochs_completed`, best epoch and value, and one
entry per session (start, end, status, from_epoch, epochs completed,
config_hash, changed settings, environment differences, `bit_exact_basis`,
event-log recovery, outcome of a failure or abort). It never holds arrays,
paths, user or host names. It is validated when a run is opened and before
every write, and written atomically.

| Information | Authoritative source |
|---|---|
| model and optimizer state, progress, history, selection | checkpoint files |
| the sequence of events of every session | `events.jsonl` |
| run summary, session outcomes, recoveries | `manifest.json` (may lag one update after a crash) |

Statuses: a session is `running` until the entry point records `completed`,
`early_stopped`, `interrupted`, `aborted` or `failed`. A session still
`running` when the run is opened again becomes `crashed`; a session found only
in the event log is added as `crashed` with `reconstructed: true`; a newer
`latest` than the manifest lists is recorded. The run's status is its last
session's (or `created`). For failed and aborted sessions `epochs_completed`
is not known and stays null; the resumable point is `last_checkpoint_epoch`.

Opening a run for resume checks manifest, event log and `latest.npz` against
each other (run id, trajectory hash, dataset fingerprint, session count, the
checkpoint epoch against the last logged `checkpoint_saved`), tolerating the
one-record lag a crash can cause.

## Command line (`nnlab/train.py`)

```bash
PYTHONPATH=src python -m nnlab.train --config configs/synthetic_smoke.json
PYTHONPATH=src python -m nnlab.train --config configs/synthetic_smoke.json \
    --resume experiments/runs/<run_id>
```

| Option | Meaning |
|---|---|
| `--config FILE` | required, also when resuming (re-validated; its trajectory hash must match) |
| `--resume RUN_DIR` | continue that run from `checkpoints/latest.npz` |
| `--recover-event-log` | with `--resume`: recover an identified unfinished last event record |
| `--data-dir DIR` | directory with the MNIST files (default `data/mnist/raw`); synthetic data ignores it |
| `--quiet` | no per-epoch lines |
| `--traceback` | full traceback for internal errors (may contain paths) |

The entry point never trains on import; it sets `VECLIB_MAXIMUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` to 4 unless already set, before
NumPy loads. It prints the configuration, hashes, dataset, backend and
environment, then one line per epoch; errors and warnings go to stderr. No
absolute path is printed (an absolute `root_dir` is shown as
`<checkpoint.root_dir>/<run_id>`). The configuration is never modified.

Signals: while training runs (inside `Trainer.fit`), the first Ctrl-C
(SIGINT) or SIGTERM requests a cooperative stop (rollback of the partial
epoch, resumable, exit code 6); a second one of either kind aborts (exit code
130). Before training starts and after it has ended (while the session's end
is recorded and the sinks are closed) the default dispositions apply: SIGTERM
terminates the process at once, SIGINT raises KeyboardInterrupt. Files stay
valid either way (atomic writes; the lock is released by the OS); a session
whose end was not recorded is marked `crashed` when the run is opened again.

| Exit code | Meaning |
|---|---|
| 0 | completed or early-stopped |
| 1 | internal error (reported with its type and message) |
| 2 | usage error |
| 3 | configuration file missing, unreadable or invalid, or its MNIST files missing or not verified |
| 4 | run or resume rejected: invalid run directory, manifest, event log or checkpoint; incompatible configuration or data; run in use |
| 5 | training failed (also: a sink or the manifest could not record a successful end) |
| 6 | interrupted cooperatively, resumable |
| 130 | aborted |

The CLI owns its sinks (event log, manifest, progress) and closes them on every
path; a sink that fails to close turns success into exit code 5.

## Inspecting a run

```bash
cat experiments/runs/<run_id>/manifest.json
PYTHONPATH=src python -c "
from nnlab.training.events import read_events
for e in read_events('experiments/runs/<run_id>/events.jsonl'):
    if e.type != 'batch_completed': print(e.seq, e.session, e.type, e.data)"
PYTHONPATH=src python -c "
from nnlab.training.checkpoint import read_checkpoint
c = read_checkpoint('experiments/runs/<run_id>/checkpoints/best.npz')
print(c.kind, c.status, c.epochs_completed, c.selector)
print({k: v.shape for k, v in c.state.arrays.items()})"
```

## Known limitations

- Durability is bounded by the OS and file system (see Atomic writes); the
  event log is not fsynced per record.
- The manifest can lag one update behind after a crash; reopening records
  what is missing but never restores state from it.
- Bit-identical continuation is only expected in the same environment; the
  BLAS library actually loaded is not inspected.
- Resuming mid-epoch is not supported; a partial epoch is repeated.
- An early-stopped run cannot be resumed; a completed run only with more epochs.
- The run lock is advisory (`flock`) and absent on Windows; it does not work
  across network file systems.
- Event-log recovery drops the unfinished record even when it was complete
  JSON that only lacked its newline (it is kept in the preserved copy).
- Only the NumPy backend.

## Not implemented

The PyTorch backend (out of scope, D23), Core ML export and Neural Engine
inference (Phase 2F), IPC and the SwiftUI application are future phases.
Training never downloads data; only `nnlab.fetch_mnist` does, when run.
