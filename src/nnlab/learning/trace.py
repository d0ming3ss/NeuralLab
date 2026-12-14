"""`TrainingStepTrace` v1: K consecutive optimizer steps, value by value (Phase 4, D34).

A trace holds, for every step, the batch the training code consumed, the forward
pass, the loss, the backpropagated errors, the gradients, the optimizer state
before and after, the update and the parameters before and after. Which tensors
a step holds is fixed by the model and the optimizer (`expected_tensors`), and so
is how each one was obtained (`TENSOR_KINDS`):

- observed: produced by the training code itself: the backend's own state
  (`state_dict` before and after the step) or a math-core function called on the
  observed parameters and batch exactly as `train_step` calls it (forward,
  cross-entropy gradient, backward). The recorder proves the second kind: the
  update those gradients imply must equal the backend's new state bit for bit,
  and the loss must equal the loss `train_step` returned, or nothing is written.
- derived: recomputed by the recorder from observed values and labelled with
  its formula (per-layer errors D_l, per-sample loss, update deltas, loss after).

Tensor names (L layers, parameters W1, b1, ..., WL, bL; layer sizes n0..nL; N
samples in the batch):

    A0..A(L-1)  (N, n_l)      layer inputs; A0 is the batch in the model dtype
    Z1..ZL      (N, n_l)      pre-activations; ZL are the logits
    y           (N,) int64    labels
    loss_per_sample (N,)      derived
    dlogits     (N, nL)       dL/dZL = (softmax(ZL) - onehot(y)) / N; this is D_L
    D1..D(L-1)  (N, n_l)      derived: D_(l-1) = (D_l @ W_l.T) * ReLU'(Z_(l-1))
    dW_l, db_l                gradients from backward
    <p>.before, <p>.after     parameters (state before / after the step)
    <p>.delta                 derived: <p>.after - <p>.before
    m.<p>.before/.after,      Adam moments; `.before` is absent on Adam's first
    v.<p>.before/.after       step (t = 0), where Adam starts from zeros

Nothing in this package imports the math core or a backend.
"""

import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

TRACE_FORMAT: Final = "nnlab.training_step_trace"
TRACE_VERSION: Final = 1
MAX_STEPS: Final = 32
OBSERVED: Final = "observed"
DERIVED: Final = "derived"
SOURCE_KINDS: Final = ("best", "latest", "init")

_ID: Final = re.compile(r"[0-9a-f]{32}")


class StepTraceError(ValueError):
    """A training-step trace is invalid or cannot be made."""


def parameter_names(num_layers: int) -> tuple[str, ...]:
    return tuple(name for layer in range(1, num_layers + 1) for name in (f"W{layer}", f"b{layer}"))


def tensor_kind(name: str) -> tuple[str, str]:
    """(availability, how it was obtained) of a tensor name."""
    if re.fullmatch(r"A\d+|Z\d+", name):
        return OBSERVED, "MLP.forward_trace on the observed parameters and batch"
    if name == "y":
        return OBSERVED, "the labels of the batch from training_batches"
    if name == "dlogits":
        return OBSERVED, "cross_entropy_grad(ZL, y), as train_step calls it"
    if re.fullmatch(r"d[Wb]\d+", name):
        return OBSERVED, "MLP.backward(dlogits), as train_step calls it"
    if re.fullmatch(r"(?:[mv]\.)?[Wb]\d+\.(?:before|after)", name):
        return OBSERVED, "backend state_dict before / after train_step"
    if name == "loss_per_sample":
        return DERIVED, "-log_softmax(ZL)[i, y_i]"
    if re.fullmatch(r"D\d+", name):
        return DERIVED, "D_(l-1) = (D_l @ W_l.T) * ReLU'(Z_(l-1)), D_L = dlogits"
    if re.fullmatch(r"[Wb]\d+\.delta", name):
        return DERIVED, "<p>.after - <p>.before"
    raise StepTraceError(f"unknown tensor name {name!r}")


def expected_tensors(layer_sizes: Sequence[int], optimizer: str, t_before: int | None,
                     batch: int, dtype: str) -> dict[str, tuple[tuple[int, ...], str]]:
    """Every tensor of one step: name -> (shape, dtype)."""
    sizes = list(layer_sizes)
    layers = len(sizes) - 1
    n = batch
    shapes: dict[str, tuple[tuple[int, ...], str]] = {}
    for layer in range(layers):
        shapes[f"A{layer}"] = ((n, sizes[layer]), dtype)
    for layer in range(1, layers + 1):
        shapes[f"Z{layer}"] = ((n, sizes[layer]), dtype)
    for layer in range(1, layers):
        shapes[f"D{layer}"] = ((n, sizes[layer]), dtype)
    shapes["y"] = ((n,), "int64")
    shapes["loss_per_sample"] = ((n,), dtype)
    shapes["dlogits"] = ((n, sizes[-1]), dtype)
    for layer in range(1, layers + 1):
        params = {f"W{layer}": (sizes[layer - 1], sizes[layer]), f"b{layer}": (sizes[layer],)}
        for name, shape in params.items():
            shapes[f"d{name}"] = (shape, dtype)
            for suffix in ("before", "after", "delta"):
                shapes[f"{name}.{suffix}"] = (shape, dtype)
            if optimizer == "adam":
                for moment in ("m", "v"):
                    shapes[f"{moment}.{name}.after"] = (shape, dtype)
                    if t_before:
                        shapes[f"{moment}.{name}.before"] = (shape, dtype)
    return shapes


def summarize(array: np.ndarray) -> dict[str, float]:
    """min, max, mean and L2 norm in float64."""
    values = np.asarray(array, dtype=np.float64)
    return {"min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "l2": float(np.sqrt(np.sum(values * values)))}


def _readonly(array: np.ndarray) -> np.ndarray:
    copy = np.array(array, copy=True, order="C")
    copy.setflags(write=False)
    return copy


@dataclasses.dataclass(frozen=True)
class StepTensor:
    name: str
    data: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise StepTraceError(f"tensor {self.name!r} must be a numpy array")
        object.__setattr__(self, "data", _readonly(self.data))

    @property
    def availability(self) -> str:
        return tensor_kind(self.name)[0]

    @property
    def how(self) -> str:
        return tensor_kind(self.name)[1]


@dataclasses.dataclass(frozen=True)
class Step:
    """One optimizer step. `rows` index the training split, `source_rows` the
    generated (or MNIST) data; `optimizer_t` is Adam's (before, after) timestep."""

    index: int
    epoch: int
    batch: int
    global_step: int
    rows: tuple[int, ...]
    source_rows: tuple[int, ...]
    loss: float
    loss_after: float
    optimizer_t: tuple[int, int] | None
    tensors: Mapping[str, StepTensor]

    def __post_init__(self) -> None:
        for key in ("index", "epoch", "batch", "global_step"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise StepTraceError(f"step {key} must be a positive integer, got {value!r}")
        rows = tuple(int(r) for r in self.rows)
        source_rows = tuple(int(r) for r in self.source_rows)
        if not rows or len(rows) != len(source_rows) or min(rows) < 0 or min(source_rows) < 0:
            raise StepTraceError("rows and source_rows must be equally long, non-empty, >= 0")
        if len(set(rows)) != len(rows):
            raise StepTraceError("a batch cannot hold a training row twice")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "source_rows", source_rows)
        for key in ("loss", "loss_after"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not np.isfinite(value):
                raise StepTraceError(f"step {key} must be a finite number, got {value!r}")
            object.__setattr__(self, key, float(value))
        if self.optimizer_t is not None:
            before, after = self.optimizer_t
            if any(isinstance(t, bool) or not isinstance(t, int) for t in (before, after)) \
                    or before < 0 or after != before + 1:
                raise StepTraceError(f"optimizer_t must be (t, t + 1), got {self.optimizer_t!r}")
            object.__setattr__(self, "optimizer_t", (before, after))
        tensors = dict(self.tensors)
        for name, tensor in tensors.items():
            if not isinstance(tensor, StepTensor) or tensor.name != name:
                raise StepTraceError(f"tensor {name!r} is not a StepTensor of that name")
        object.__setattr__(self, "tensors", tensors)

    @property
    def size(self) -> int:
        return len(self.rows)

    def array(self, name: str) -> np.ndarray:
        return self.tensors[name].data


def _plain_json(value: Any, name: str) -> Any:
    """A deep copy that holds only JSON types; non-finite numbers are rejected."""
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v, f"{name}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v, f"{name}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, float) and not np.isfinite(value):
        raise StepTraceError(f"{name} is not finite")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise StepTraceError(f"{name} has a non-JSON value of type {type(value).__name__}")


@dataclasses.dataclass(frozen=True)
class StepTrace:
    """A validated training-step trace. JSON-like fields are plain copies.

    source       {"kind": "best"|"latest", "checkpoint": "checkpoints/<kind>.npz",
                  "sha256", "epochs_completed", "step"} or
                 {"kind": "init", "config_hash"}
    model        {"layer_sizes", "dtype", "num_parameters"}
    optimizer    the backend's optimizer settings ({"name", "learning_rate", ...})
    training     {"batch_size", "shuffle", "drop_last", "num_batches"} (per epoch)
    dataset      {"kind", "fingerprint", "train_size", "dtype"}
    environment  the recording environment; `environment_differences` lists how it
                 differs from the one that wrote the source checkpoint
    in_run       whether the run itself performed these steps (from its latest
                 checkpoint); False: a continuation the run never trained
    """

    trace_id: str
    created: str
    run_id: str
    source: Mapping[str, Any]
    model: Mapping[str, Any]
    optimizer: Mapping[str, Any]
    training: Mapping[str, Any]
    dataset: Mapping[str, Any]
    environment: Mapping[str, Any]
    environment_differences: tuple[str, ...]
    in_run: bool
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not _ID.fullmatch(self.trace_id):
            raise StepTraceError(f"trace_id must be 32 lowercase hex digits, got {self.trace_id!r}")
        for key in ("created", "run_id"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise StepTraceError(f"{key} must be a non-empty string")
        for key in ("source", "model", "optimizer", "training", "dataset", "environment"):
            value = getattr(self, key)
            if not isinstance(value, Mapping):
                raise StepTraceError(f"{key} must be an object")
            object.__setattr__(self, key, _plain_json(value, key))
        differences = tuple(self.environment_differences)
        if not all(isinstance(d, str) for d in differences):
            raise StepTraceError("environment_differences must be strings")
        object.__setattr__(self, "environment_differences", differences)
        if not isinstance(self.in_run, bool):
            raise StepTraceError("in_run must be true or false")
        self._check_source()
        self._check_model()
        self._check_steps()

    def _check_source(self) -> None:
        source = self.source
        kind = source.get("kind")
        if kind not in SOURCE_KINDS:
            raise StepTraceError(f"source.kind must be one of {SOURCE_KINDS}, got {kind!r}")
        keys = {"kind", "config_hash"} if kind == "init" else \
            {"kind", "checkpoint", "sha256", "epochs_completed", "step"}
        if set(source) != keys:
            raise StepTraceError(f"source must have the keys {sorted(keys)}, got {sorted(source)}")
        if kind != "init":
            if source["checkpoint"] != f"checkpoints/{kind}.npz":
                raise StepTraceError("source.checkpoint must name the checkpoint of its kind")
            for key in ("epochs_completed", "step"):
                value = source[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise StepTraceError(f"source.{key} must be an integer >= 0")

    def _check_model(self) -> None:
        model, optimizer, training = self.model, self.optimizer, self.training
        if set(model) != {"layer_sizes", "dtype", "num_parameters"}:
            raise StepTraceError("model must have layer_sizes, dtype and num_parameters")
        sizes = model["layer_sizes"]
        if not isinstance(sizes, list) or len(sizes) < 2 or any(
                isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in sizes):
            raise StepTraceError(f"invalid layer_sizes {sizes!r}")
        if model["dtype"] not in ("float32", "float64"):
            raise StepTraceError(f"model dtype must be float32 or float64, got {model['dtype']!r}")
        count = sum(a * b + b for a, b in zip(sizes, sizes[1:]))
        if model["num_parameters"] != count:
            raise StepTraceError(f"num_parameters must be {count}")
        name = optimizer.get("name")
        keys = {"name", "learning_rate"} | ({"beta1", "beta2", "eps"} if name == "adam" else set())
        if name not in ("sgd", "adam") or set(optimizer) != keys:
            raise StepTraceError(f"optimizer must be sgd or adam with the keys {sorted(keys)}")
        for key in keys - {"name"}:
            value = optimizer[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StepTraceError(f"optimizer.{key} must be a number")
        if set(training) != {"batch_size", "shuffle", "drop_last", "num_batches"}:
            raise StepTraceError("training must have batch_size, shuffle, drop_last, num_batches")
        for key in ("batch_size", "num_batches"):
            value = training[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise StepTraceError(f"training.{key} must be a positive integer")

    def _check_steps(self) -> None:
        steps = tuple(self.steps)
        if not 1 <= len(steps) <= MAX_STEPS:
            raise StepTraceError(f"a trace holds 1 to {MAX_STEPS} steps, got {len(steps)}")
        object.__setattr__(self, "steps", steps)
        sizes, dtype = self.model["layer_sizes"], self.model["dtype"]
        adam = self.optimizer["name"] == "adam"
        num_batches = self.training["num_batches"]
        for position, step in enumerate(steps, start=1):
            if not isinstance(step, Step):
                raise StepTraceError("steps must be Step objects")
            if step.index != position:
                raise StepTraceError(f"step {position} has index {step.index}")
            if adam != (step.optimizer_t is not None):
                raise StepTraceError(f"step {position}: optimizer_t must be given for Adam only")
            if step.batch > num_batches:
                raise StepTraceError(f"step {position}: batch {step.batch} > {num_batches}")
            if step.size > self.training["batch_size"]:
                raise StepTraceError(f"step {position} holds more samples than batch_size")
            if position > 1:
                previous = steps[position - 2]
                follows = (step.epoch, step.batch) == (previous.epoch, previous.batch + 1) or (
                    previous.batch == num_batches and (step.epoch, step.batch)
                    == (previous.epoch + 1, 1))
                if not follows or step.global_step != previous.global_step + 1:
                    raise StepTraceError(f"step {position} does not follow step {position - 1}")
                if adam and step.optimizer_t[0] != previous.optimizer_t[1]:
                    raise StepTraceError(f"step {position}: Adam timestep does not continue")
            t_before = step.optimizer_t[0] if adam else None
            expected = expected_tensors(sizes, self.optimizer["name"], t_before, step.size, dtype)
            if set(step.tensors) != set(expected):
                missing = sorted(set(expected) - set(step.tensors))
                extra = sorted(set(step.tensors) - set(expected))
                raise StepTraceError(f"step {position}: missing tensors {missing}, unexpected {extra}")
            for name, (shape, kind) in expected.items():
                data = step.array(name)
                if data.shape != shape or data.dtype != np.dtype(kind):
                    raise StepTraceError(f"step {position}: {name} must be {kind} {shape}, "
                                         f"got {data.dtype} {data.shape}")
                if data.dtype.kind == "f" and not np.isfinite(data).all():
                    raise StepTraceError(f"step {position}: {name} holds non-finite values")
            labels = step.array("y")
            if labels.min() < 0 or labels.max() >= sizes[-1]:
                raise StepTraceError(f"step {position}: labels outside [0, {sizes[-1]})")

    @property
    def num_layers(self) -> int:
        return len(self.model["layer_sizes"]) - 1

    @property
    def size_bytes(self) -> int:
        return sum(t.data.nbytes for s in self.steps for t in s.tensors.values())
