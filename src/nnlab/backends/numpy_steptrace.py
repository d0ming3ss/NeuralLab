"""Recording training steps of the NumPy backend as a `StepTrace` (Phase 4A, D35).

The recorder trains nothing of its own. For each step it

1. reads the backend's state (`state_dict`): parameters and optimizer state before;
2. builds `MLP.from_params` from exactly those parameters and calls the math-core
   functions `train_step` calls, in the same order, on the same batch:
   `forward` / `forward_trace`, `cross_entropy`, `cross_entropy_grad`, `backward`;
3. lets the backend take the real step (`train_step`) and reads its new state;
4. proves that step 2 mirrored step 3: the loss must equal the loss `train_step`
   returned, and the public optimizer of the math core, applied to copies of the
   state before with the gradients of step 2, must give the backend's new state
   bit for bit. Otherwise recording stops and nothing is written.

The batches are those of `training_batches` for the run's seeds, in the order a
resume from the source checkpoint (or a fresh run, for `init`) consumes them.
Neither the run directory nor any checkpoint is modified.

`exact_checks` recomputes, in the model dtype and with the math core, what the
recorder derived or mirrored; its results are bit-exact only in an environment
equal to the one that recorded the trace (same NumPy/BLAS).
"""

import hashlib
import uuid
from datetime import datetime, timezone
from os import PathLike
from pathlib import Path
from typing import Any, Final

import numpy as np

from nnlab.backends import create_backend
from nnlab.data import build_dataset
from nnlab.data.batching import epoch_order, training_batches
from nnlab.inference.verify import Check
from nnlab.learning.trace import MAX_STEPS, Step, StepTensor, StepTrace, StepTraceError
from nnlab.numpy_nn import activations, losses
from nnlab.numpy_nn.model import MLP
from nnlab.numpy_nn.optimizers import SGD, Adam
from nnlab.training.checkpoint import Checkpoint, environment_differences, read_checkpoint
from nnlab.training.environment import describe_environment
from nnlab.training.events import format_timestamp
from nnlab.training.seeding import RandomStreams

CHECKPOINT_DIR: Final = "checkpoints"


class RecordingError(StepTraceError):
    """The step could not be recorded faithfully; nothing was written."""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _num_batches(size: int, batch_size: int, drop_last: bool) -> int:
    return size // batch_size if drop_last else -(-size // batch_size)


def _params(state, names) -> dict[str, np.ndarray]:
    return {name: state.arrays[f"model.{name}"] for name in names}


def _moments(state, names, moment: str) -> dict[str, np.ndarray] | None:
    keys = [f"optimizer.{moment}.{name}" for name in names]
    if not all(key in state.arrays for key in keys):
        return None
    return {name: state.arrays[key] for name, key in zip(names, keys)}


def _mirror_optimizer(settings, params, t, m, v, grads) -> dict[str, dict[str, np.ndarray]]:
    """Apply the math core's optimizer to copies of a state; return its params (and m, v)."""
    params = {name: np.array(value, copy=True) for name, value in params.items()}
    if settings.name == "sgd":
        SGD(settings.learning_rate).step(params, grads)
        return {"params": params}
    optimizer = Adam(settings.learning_rate, settings.beta1, settings.beta2, settings.eps)
    if t:
        optimizer.t = t
        optimizer.m = {k: np.array(value, copy=True) for k, value in m.items()}
        optimizer.v = {k: np.array(value, copy=True) for k, value in v.items()}
    optimizer.step(params, grads)
    return {"params": params, "m": optimizer.m, "v": optimizer.v}


def _derived_errors(params, pre_activations, dlogits, num_layers) -> dict[int, np.ndarray]:
    """D_l for l = 1..L, with the formula and call order of `MLP.backward`."""
    errors = {num_layers: dlogits}
    delta = dlogits
    for layer in range(num_layers, 1, -1):
        mask = activations.relu_derivative(pre_activations[layer - 2])
        delta = (delta @ params[f"W{layer}"].T) * mask
        errors[layer - 1] = delta
    return errors


def _record_step(backend, config, x, y, names, num_layers) -> dict[str, Any]:
    dtype = np.dtype(config.model.dtype)
    before = backend.state_dict()
    params = _params(before, names)
    model = MLP.from_params(params, dtype=dtype)
    a0 = x.astype(dtype, copy=False)
    traced = model.forward_trace(a0)
    logits = model.forward(a0)
    if not np.array_equal(logits, traced.pre_activations[-1]):
        raise RecordingError("forward and forward_trace disagree")
    loss = losses.cross_entropy(logits, y)
    dlogits = losses.cross_entropy_grad(logits, y)
    grads = model.backward(dlogits)

    result = backend.train_step(x, y)
    after = backend.state_dict()
    if result.loss != loss:
        raise RecordingError(f"train_step reported loss {result.loss!r}, the mirror {loss!r}")
    t_before = before.meta["optimizer"].get("t")
    mirrored = _mirror_optimizer(config.optimizer, params, t_before, _moments(before, names, "m"),
                                 _moments(before, names, "v"), grads)
    for name in names:
        if not np.array_equal(mirrored["params"][name], after.arrays[f"model.{name}"]):
            raise RecordingError(f"the mirrored update of {name} differs from the backend's")
        for moment in ("m", "v"):
            if moment in mirrored and not np.array_equal(
                    mirrored[moment][name], after.arrays[f"optimizer.{moment}.{name}"]):
                raise RecordingError(f"the mirrored {moment}.{name} differs from the backend's")

    errors = _derived_errors(params, traced.pre_activations, dlogits, num_layers)
    log_probs = activations.log_softmax(logits)
    per_sample = -log_probs[np.arange(y.size), y]
    after_params = _params(after, names)
    loss_after = losses.cross_entropy(MLP.from_params(after_params, dtype=dtype).logits(a0), y)

    tensors: dict[str, np.ndarray] = {"y": y.astype(np.int64), "dlogits": dlogits,
                                      "loss_per_sample": per_sample.astype(dtype)}
    for layer, value in enumerate(traced.inputs):
        tensors[f"A{layer}"] = value
    for layer, value in enumerate(traced.pre_activations, start=1):
        tensors[f"Z{layer}"] = value
    for layer in range(1, num_layers):
        tensors[f"D{layer}"] = errors[layer]
    for name in names:
        tensors[f"d{name}"] = grads[name]
        tensors[f"{name}.before"] = params[name]
        tensors[f"{name}.after"] = after_params[name]
        tensors[f"{name}.delta"] = after_params[name] - params[name]
    t = None
    if config.optimizer.name == "adam":
        t = (before.meta["optimizer"]["t"], after.meta["optimizer"]["t"])
        for moment in ("m", "v"):
            previous = _moments(before, names, moment)
            for name in names:
                tensors[f"{moment}.{name}.after"] = after.arrays[f"optimizer.{moment}.{name}"]
                if previous is not None:
                    tensors[f"{moment}.{name}.before"] = previous[name]
    return {"tensors": tensors, "loss": loss, "loss_after": loss_after, "optimizer_t": t}


def _source(run: Path, kind: str) -> tuple[Checkpoint, Checkpoint, dict[str, Any]]:
    """(checkpoint to start from or None for init, latest checkpoint, source record)."""
    latest_path = run / CHECKPOINT_DIR / "latest.npz"
    latest = read_checkpoint(latest_path)
    if kind == "init":
        return None, latest, {"kind": "init", "config_hash": latest.config_hash}
    path = run / CHECKPOINT_DIR / f"{kind}.npz"
    checkpoint = latest if kind == "latest" else read_checkpoint(path)
    record = {"kind": kind, "checkpoint": f"{CHECKPOINT_DIR}/{kind}.npz",
              "sha256": _file_sha256(path), "epochs_completed": checkpoint.epochs_completed,
              "step": checkpoint.step}
    return checkpoint, latest, record


def prepare(run: str | PathLike[str], *, source: str, data_dir=None):
    """(backend at the source state, config, dataset, start checkpoint or None, latest, record)."""
    run = Path(run)
    if source not in ("best", "latest", "init"):
        raise StepTraceError(f"source must be best, latest or init, got {source!r}")
    checkpoint, latest, record = _source(run, source)
    config = latest.config
    if config.backend != "numpy":
        raise StepTraceError(f"only the numpy backend can be traced, the run uses {config.backend!r}")
    if checkpoint is not None and checkpoint.config_hash != latest.config_hash:
        raise StepTraceError("the source checkpoint and the latest checkpoint have different configs")
    dataset = build_dataset(config.data, RandomStreams.from_config(config), data_dir=data_dir)
    if dataset.fingerprint != latest.dataset_fingerprint:
        raise StepTraceError("the regenerated dataset does not match the run's dataset fingerprint")
    backend = create_backend(config)
    if checkpoint is not None:
        backend.load_state_dict(checkpoint.state)
    return backend, config, dataset, checkpoint, latest, record


def batches_from(config, dataset, *, epoch: int, batch: int):
    """Yield (epoch, batch, rows, x, y) from `batch` of `epoch` on, across epochs.

    x and y come from `training_batches`, the generator the trainer uses; rows are
    recomputed with `epoch_order` and must select exactly those samples.
    """
    settings = config.training
    streams = RandomStreams.from_config(config)
    train = dataset.train
    while True:
        order = epoch_order(len(train), epoch=epoch, streams=streams, shuffle=settings.shuffle)
        generator = training_batches(train, settings.batch_size, epoch=epoch, streams=streams,
                                     shuffle=settings.shuffle, drop_last=settings.drop_last)
        for index, (x, y) in enumerate(generator, start=1):
            if index < batch:
                continue
            rows = order[(index - 1) * settings.batch_size:][:len(y)]
            if not (np.array_equal(train.X[rows], x) and np.array_equal(train.y[rows], y)):
                raise RecordingError("epoch_order does not select the batch of training_batches")
            yield epoch, index, rows, x, y
        epoch, batch = epoch + 1, 1


def record_step_trace(run: str | PathLike[str], *, source: str = "latest", steps: int = 1,
                      data_dir: str | PathLike[str] | None = None) -> StepTrace:
    """Record `steps` consecutive optimizer steps after `source` of the run in `run`."""
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_STEPS:
        raise StepTraceError(f"steps must be an integer in [1, {MAX_STEPS}], got {steps!r}")
    run = Path(run)
    backend, config, dataset, checkpoint, latest, record = prepare(run, source=source,
                                                                  data_dir=data_dir)
    environment = describe_environment()
    differences = environment_differences((checkpoint or latest).environment, environment)
    sizes = list(config.model.layer_sizes)
    num_layers = len(sizes) - 1
    names = tuple(f"{p}{layer}" for layer in range(1, num_layers + 1) for p in ("W", "b"))
    settings = config.training
    num_batches = _num_batches(len(dataset.train), settings.batch_size, settings.drop_last)
    start_epoch = 1 if checkpoint is None else checkpoint.epochs_completed + 1
    first_step = 1 if checkpoint is None else checkpoint.step + 1

    recorded = []
    batches = batches_from(config, dataset, epoch=start_epoch, batch=1)
    for index in range(1, steps + 1):
        epoch, batch, rows, x, y = next(batches)
        values = _record_step(backend, config, x, y, names, num_layers)
        recorded.append(Step(
            index=index, epoch=epoch, batch=batch, global_step=first_step + index - 1,
            rows=tuple(int(r) for r in rows),
            source_rows=tuple(int(r) for r in dataset.train.indices[rows]),
            loss=values["loss"], loss_after=values["loss_after"],
            optimizer_t=values["optimizer_t"],
            tensors={name: StepTensor(name, data) for name, data in values["tensors"].items()},
        ))
    description = backend.describe()
    return StepTrace(
        trace_id=uuid.uuid4().hex, created=format_timestamp(datetime.now(timezone.utc)),
        run_id=latest.run_id, source=record,
        model={"layer_sizes": sizes, "dtype": config.model.dtype,
               "num_parameters": description["num_parameters"]},
        optimizer=description["optimizer"],
        training={"batch_size": settings.batch_size, "shuffle": settings.shuffle,
                  "drop_last": settings.drop_last, "num_batches": num_batches},
        dataset={"kind": config.data.kind, "fingerprint": dataset.fingerprint,
                 "train_size": len(dataset.train), "dtype": dataset.train.X.dtype.name},
        environment=environment, environment_differences=differences,
        in_run=latest.step >= first_step + steps - 1,
        steps=tuple(recorded),
    )


# --- checks that need the math core or the run ----------------------------------------


def exact_checks(trace: StepTrace) -> list[Check]:
    """Bit-exact recomputation in the model dtype (only meaningful in the recording
    environment; elsewhere they are reported as not checked)."""
    if trace.environment != describe_environment():
        return [Check("exact", None, note="the environment differs from the recording one; "
                      "bit-exact results are not expected")]
    checks = []
    names = tuple(f"{p}{layer}" for layer in range(1, trace.num_layers + 1) for p in ("W", "b"))
    from nnlab.training.config import OptimizerConfig

    settings = OptimizerConfig(**trace.optimizer)
    for step in trace.steps:
        at = f"step {step.index}"
        params = {name: step.array(f"{name}.before") for name in names}
        model = MLP.from_params(params, dtype=np.dtype(trace.model["dtype"]))
        a0 = step.array("A0")
        traced = model.forward_trace(a0)
        same_forward = all(np.array_equal(step.array(f"A{i}"), v) for i, v in enumerate(traced.inputs)) \
            and all(np.array_equal(step.array(f"Z{i}"), v)
                    for i, v in enumerate(traced.pre_activations, start=1))
        logits = model.forward(a0)
        y = step.array("y")
        same_loss = losses.cross_entropy(logits, y) == step.loss
        dlogits = losses.cross_entropy_grad(logits, y)
        grads = model.backward(dlogits)
        same_grads = np.array_equal(dlogits, step.array("dlogits")) and all(
            np.array_equal(grads[name], step.array(f"d{name}")) for name in names)
        errors = _derived_errors(params, traced.pre_activations, dlogits, trace.num_layers)
        same_errors = all(np.array_equal(errors[layer], step.array(f"D{layer}"))
                          for layer in range(1, trace.num_layers))
        tied = all(np.array_equal(step.array(f"A{layer - 1}").T @ errors[layer],
                                  step.array(f"dW{layer}"))
                   for layer in range(1, trace.num_layers + 1))
        checks.append(Check(f"{at}.forward.exact", bool(same_forward)))
        checks.append(Check(f"{at}.loss.exact", bool(same_loss)))
        checks.append(Check(f"{at}.gradients.exact", bool(same_grads)))
        checks.append(Check(f"{at}.errors.exact", bool(same_errors and tied),
                            note="D_l recomputed; A_(l-1).T @ D_l == dW_l bit for bit"))
        t = step.optimizer_t[0] if step.optimizer_t else None
        moments = {m: {n: step.array(f"{m}.{n}.before") for n in names}
                   for m in ("m", "v")} if t else {"m": None, "v": None}
        mirrored = _mirror_optimizer(settings, params, t, moments["m"], moments["v"],
                                     {n: step.array(f"d{n}") for n in names})
        same_update = all(np.array_equal(mirrored["params"][n], step.array(f"{n}.after"))
                          for n in names) and all(
            np.array_equal(mirrored[m][n], step.array(f"{m}.{n}.after"))
            for m in ("m", "v") if m in mirrored for n in names)
        checks.append(Check(f"{at}.update.exact", bool(same_update),
                            note="the math core's optimizer on the recorded state and gradients"))
    return checks


def replay_checks(trace: StepTrace, run: str | PathLike[str],
                  data_dir: str | PathLike[str] | None = None) -> list[Check]:
    """Re-run the steps with a fresh backend from the same source and compare.

    The batches are regenerated from the run's configuration and must equal the
    recorded A0 and y; the backend state after each step must equal the trace bit
    for bit (in another environment this is reported, not expected).
    """
    run = Path(run)
    source = trace.source
    if source["kind"] != "init":
        path = run / source["checkpoint"]
        if not path.exists() or _file_sha256(path) != source["sha256"]:
            return [Check("replay", None, note=f"{source['checkpoint']} is not the file the "
                          "trace was recorded from (changed or missing)")]
    backend, config, dataset, checkpoint, latest, _ = prepare(run, source=source["kind"],
                                                              data_dir=data_dir)
    if latest.run_id != trace.run_id:
        return [Check("replay", False, note="the run directory belongs to another run")]
    exact_basis = trace.environment == describe_environment()
    names = tuple(f"{p}{layer}" for layer in range(1, trace.num_layers + 1) for p in ("W", "b"))
    first = trace.steps[0]
    batches = batches_from(config, dataset, epoch=first.epoch, batch=first.batch)
    checks = []
    for step in trace.steps:
        at = f"step {step.index}"
        epoch, batch, rows, x, y = next(batches)
        same_batch = (epoch, batch) == (step.epoch, step.batch) \
            and tuple(int(r) for r in rows) == step.rows \
            and np.array_equal(x.astype(trace.model["dtype"]), step.array("A0")) \
            and np.array_equal(y, step.array("y"))
        checks.append(Check(f"{at}.batch", bool(same_batch),
                            note="regenerated batch equals the recorded A0 and y"))
        result = backend.train_step(x, y)
        state = backend.state_dict()
        same = result.loss == step.loss and all(
            np.array_equal(state.arrays[f"model.{n}"], step.array(f"{n}.after")) for n in names)
        if trace.optimizer["name"] == "adam":
            same = same and state.meta["optimizer"]["t"] == step.optimizer_t[1] and all(
                np.array_equal(state.arrays[f"optimizer.{m}.{n}"], step.array(f"{m}.{n}.after"))
                for m in ("m", "v") for n in names)
        if same or exact_basis:
            checks.append(Check(f"{at}.replay", bool(same),
                                note="fresh backend, same source: state after the step "
                                     "equals the trace bit for bit"))
        else:
            checks.append(Check(f"{at}.replay", None, note="differs, but the environment "
                                "differs from the recording one"))
    return checks
