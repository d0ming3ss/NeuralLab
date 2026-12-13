"""Inference sessions: plan the stages, execute them with an engine, build the trace.

Stage plan for an MLP with L layers (tensor ids in brackets):

    input            [input]                 the raw input as given
    pre.1 … pre.K    [pre.1 … pre.K]         one stage per preprocessing step
    model.input      [a0]                    validated, cast to the model dtype
    L1.linear        [z1] = a0·W1 + b1
    L1.relu          [a1] = max(z1, 0)
    …
    LL.linear        [zL] = logits
    post.softmax     [probabilities]         post-model, computed by the engine
    post.argmax      [prediction, ranking]   argmax and descending order of the logits

Modes:
- instant: `session.run(sample)` executes every stage and returns a complete trace.
- step: `session.start(sample)` returns a `StepRun`; each `next()` reveals the
  next stage. Input and preprocessing stages are executed one by one. The model
  itself is executed by the engine in a single pass when its first stage is
  requested (`backend.model_pass == "single"`), and its stages are then revealed
  in order: every revealed value comes from that one real execution, nothing is
  recomputed for display. Postprocessing likewise runs once at `post.softmax`.
  A `StepRun` that is not finished yields an incomplete trace holding only the
  stages executed so far.

Engines (`InferenceEngine`) return arrays for the tensors they can expose and a
reason for each they cannot; the session never fills a gap.
"""

import collections
import dataclasses
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Final, Protocol

import numpy as np

from nnlab.inference.inputs import InputError, InputSample, PreprocessStep
from nnlab.inference.model import ModelSnapshot
from nnlab.inference.trace import (
    OBSERVED,
    PARAMETER,
    UNAVAILABLE,
    InferenceTrace,
    Stage,
    TensorRecord,
    TraceError,
)
from nnlab.training.events import format_timestamp

DEFAULT_RETAIN: Final = 256
DEFAULT_MAX_TRACE_BYTES: Final = 64 * 2**20
POST_TENSORS: Final = ("probabilities", "prediction", "ranking")


class InferenceError(RuntimeError):
    """An engine failed or returned something that does not fit the plan."""


class TraceTooLargeError(InferenceError):
    """A trace would exceed the session's byte limit."""


@dataclasses.dataclass(frozen=True)
class ModelPass:
    """What an engine returns for the model section.

    `tensors` maps every model tensor id (a0, z1, a1, ..., zL) either to an array
    or to None; `unavailable` gives the reason for every None.
    """

    tensors: Mapping[str, np.ndarray | None]
    unavailable: Mapping[str, str]
    duration_ns: int


class InferenceEngine(Protocol):
    """A backend that executes a `ModelSnapshot`."""

    model: ModelSnapshot

    def describe(self) -> Mapping[str, Any]:
        """The trace's `backend` section (name, precision, versions, function,
        compute_units, device_evidence, model_pass)."""
        ...

    def run_model(self, x: np.ndarray) -> ModelPass:
        """Execute the model on a preprocessed batch (N, D)."""
        ...

    def postprocess(self, logits: np.ndarray) -> Mapping[str, np.ndarray]:
        """probabilities (N, C), prediction (N,) int64, ranking (N, C) int64."""
        ...


# --- plan -------------------------------------------------------------------------


def model_tensor_ids(num_layers: int) -> list[str]:
    ids = ["a0"]
    for layer in range(1, num_layers + 1):
        ids.append(f"z{layer}")
        if layer < num_layers:
            ids.append(f"a{layer}")
    return ids


def _role(tensor_id: str, num_layers: int) -> str:
    if tensor_id == "input":
        return "input"
    if tensor_id.startswith("pre."):
        return "preprocessed"
    if tensor_id == "a0":
        return "model_input"
    if tensor_id == f"z{num_layers}":
        return "logits"
    if tensor_id.startswith("z"):
        return "pre_activation"
    if tensor_id.startswith("a"):
        return "activation"
    return tensor_id  # probabilities, prediction, ranking


def plan_stages(model: ModelSnapshot, num_steps: int) -> list[Stage]:
    stages = [Stage(id="input", kind="input", layer=None, inputs=(), outputs=("input",))]
    previous = "input"
    for k in range(1, num_steps + 1):
        stages.append(Stage(id=f"pre.{k}", kind="preprocess", layer=None,
                            inputs=(previous,), outputs=(f"pre.{k}",)))
        previous = f"pre.{k}"
    stages.append(Stage(id="model.input", kind="model_input", layer=None,
                        inputs=(previous,), outputs=("a0",)))
    last = model.num_layers
    for layer in range(1, last + 1):
        stages.append(Stage(id=f"L{layer}.linear", kind="linear", layer=layer,
                            inputs=(f"a{layer - 1}", f"W{layer}", f"b{layer}"),
                            outputs=(f"z{layer}",)))
        if layer < last:
            stages.append(Stage(id=f"L{layer}.relu", kind="relu", layer=layer,
                                inputs=(f"z{layer}",), outputs=(f"a{layer}",)))
    stages.append(Stage(id="post.softmax", kind="postprocess", layer=None,
                        inputs=(f"z{last}",), outputs=("probabilities",)))
    stages.append(Stage(id="post.argmax", kind="postprocess", layer=None,
                        inputs=(f"z{last}",), outputs=("prediction", "ranking")))
    return stages


def parameter_records(model: ModelSnapshot) -> dict[str, TensorRecord]:
    return {name: TensorRecord(id=name, role="parameter", availability=PARAMETER,
                               shape=array.shape, dtype=array.dtype.name, parameter=name)
            for name, array in model.params.items()}


# --- execution --------------------------------------------------------------------

_MODEL_NOTE: Final = "model executed in a single pass; see timing.model_pass_ns"
_POST_NOTE: Final = "postprocessing executed together; see timing.postprocess_ns"


class StepRun:
    """A stage-by-stage execution. Use `next()` until it returns None, then `trace()`."""

    def __init__(self, session: "InferenceSession", sample: InputSample, mode: str) -> None:
        self._session = session
        self._engine = session.engine
        self._model = session.engine.model
        self._sample = sample
        self._mode = mode
        self._steps = session.preprocessing
        self._plan = plan_stages(self._model, len(self._steps))
        self._done: list[Stage] = []
        self._tensors: dict[str, TensorRecord] = parameter_records(self._model)
        self._arrays: dict[str, np.ndarray] = {}
        self._pending_model: dict[str, TensorRecord] | None = None
        self._pending_post: dict[str, TensorRecord] | None = None
        self._timing: dict[str, int | None] = {"preprocess_ns": 0, "model_pass_ns": None,
                                               "postprocess_ns": None}
        self._backend = dict(self._engine.describe())
        self._trace_id = uuid.uuid4().hex
        self._created = format_timestamp(datetime.now(timezone.utc))
        self._finished_trace: InferenceTrace | None = None

    @property
    def finished(self) -> bool:
        return len(self._done) == len(self._plan)

    @property
    def planned_stages(self) -> tuple[Stage, ...]:
        return tuple(self._plan)

    def next(self) -> Stage | None:
        """Execute (or reveal) the next stage and return it; None when everything ran."""
        if self.finished:
            return None
        stage = self._plan[len(self._done)]
        if stage.kind == "input":
            self._add_observed("input", self._sample.x)
            stage = dataclasses.replace(stage, note="the input as given")
        elif stage.kind == "preprocess":
            step = self._steps[int(stage.id.split(".")[1]) - 1]
            start = time.perf_counter_ns()
            try:
                result = np.asarray(step.apply(self._arrays[stage.inputs[0]]))
            except InputError:
                raise
            except Exception as error:
                raise InputError(f"preprocessing step {step.name!r} failed: {error}") from error
            duration = time.perf_counter_ns() - start
            if result.ndim < 1 or result.shape[0] != self._sample.x.shape[0]:
                raise InputError(f"preprocessing step {step.name!r} changed the batch size")
            self._timing["preprocess_ns"] += duration
            self._add_observed(stage.outputs[0], result)
            stage = dataclasses.replace(stage, duration_ns=duration)
        elif stage.kind in ("model_input", "linear", "relu"):
            if self._pending_model is None:
                self._execute_model(self._arrays[stage.inputs[0]])
            self._reveal(stage, self._pending_model)
            stage = dataclasses.replace(stage, note=_MODEL_NOTE)
        else:
            if self._pending_post is None:
                self._execute_post()
            self._reveal(stage, self._pending_post)
            stage = dataclasses.replace(stage, note=_POST_NOTE)
        self._done.append(stage)
        self._check_size()
        return stage

    def run_all(self) -> InferenceTrace:
        while self.next() is not None:
            pass
        return self.trace()

    # --- engine calls ----------------------------------------------------------

    def _execute_model(self, x: np.ndarray) -> None:
        if x.ndim != 2:
            raise InputError(f"the model input must be (N, D) after preprocessing, got {x.shape}; "
                             "add a Flatten step")
        result = self._engine.run_model(x)
        if not isinstance(result, ModelPass):
            raise InferenceError("engine.run_model must return a ModelPass")
        expected = model_tensor_ids(self._model.num_layers)
        if set(result.tensors) != set(expected):
            raise InferenceError(f"engine returned tensors {sorted(result.tensors)}, "
                                 f"expected {sorted(expected)}")
        n = x.shape[0]
        sizes = self._model.layer_sizes
        records = {}
        for tensor_id in expected:
            array = result.tensors[tensor_id]
            role = _role(tensor_id, self._model.num_layers)
            width = sizes[int(tensor_id[1:])]
            if array is None:
                reason = result.unavailable.get(tensor_id)
                if not reason:
                    raise InferenceError(f"engine gave no value and no reason for {tensor_id!r}")
                records[tensor_id] = TensorRecord(id=tensor_id, role=role, availability=UNAVAILABLE,
                                                  shape=(n, width), dtype=None, reason=reason)
            else:
                array = np.asarray(array)
                if array.shape != (n, width):
                    raise InferenceError(f"engine returned {tensor_id} with shape {array.shape}, "
                                         f"expected {(n, width)}")
                records[tensor_id] = TensorRecord(id=tensor_id, role=role, availability=OBSERVED,
                                                  shape=None, dtype=None, data=array)
        logits_id = f"z{self._model.num_layers}"
        if records[logits_id].data is None:
            raise InferenceError("the engine did not expose the logits")
        self._timing["model_pass_ns"] = int(result.duration_ns)
        self._pending_model = records

    def _execute_post(self) -> None:
        logits = self._pending_model[f"z{self._model.num_layers}"].data
        start = time.perf_counter_ns()
        result = self._engine.postprocess(logits)
        self._timing["postprocess_ns"] = time.perf_counter_ns() - start
        if set(result) != set(POST_TENSORS):
            raise InferenceError(f"engine.postprocess returned {sorted(result)}")
        n, classes = logits.shape
        shapes = {"probabilities": (n, classes), "prediction": (n,), "ranking": (n, classes)}
        records = {}
        for key in POST_TENSORS:
            array = np.asarray(result[key])
            if array.shape != shapes[key]:
                raise InferenceError(f"{key} has shape {array.shape}, expected {shapes[key]}")
            records[key] = TensorRecord(id=key, role=key, availability=OBSERVED,
                                        shape=None, dtype=None, data=array)
        self._pending_post = records

    def _reveal(self, stage: Stage, pending: dict[str, TensorRecord]) -> None:
        for tensor_id in stage.outputs:
            record = pending[tensor_id]
            self._tensors[tensor_id] = record
            if record.data is not None:
                self._arrays[tensor_id] = record.data

    def _add_observed(self, tensor_id: str, array: np.ndarray) -> None:
        record = TensorRecord(id=tensor_id, role=_role(tensor_id, self._model.num_layers),
                              availability=OBSERVED, shape=None, dtype=None, data=array)
        self._tensors[tensor_id] = record
        self._arrays[tensor_id] = record.data

    def _check_size(self) -> None:
        total = sum(r.nbytes for r in self._tensors.values())
        if total > self._session.max_trace_bytes:
            raise TraceTooLargeError(f"trace would hold {total} bytes, limit "
                                     f"{self._session.max_trace_bytes}")

    # --- result ----------------------------------------------------------------

    def trace(self) -> InferenceTrace:
        """The trace of every stage executed so far (complete once `finished`)."""
        if self._finished_trace is not None:
            return self._finished_trace
        expected = [t for s in self._plan for t in s.outputs] + list(self._model.params)
        last = self._model.num_layers
        present = set(self._tensors)
        output = {"logits": f"z{last}" if f"z{last}" in present else None,
                  "probabilities": "probabilities" if "probabilities" in present else None,
                  "prediction": "prediction" if "prediction" in present else None,
                  "ranking": "ranking" if "ranking" in present else None}
        source = dict(self._sample.source)
        source["label"] = self._sample.label
        try:
            trace = InferenceTrace(
                trace_id=self._trace_id,
                created=self._created,
                mode=self._mode,
                complete=self.finished,
                model=self._model.describe(),
                backend=self._backend,
                input={"source": source,
                       "preprocessing": [{"name": s.name, "params": dict(s.params())}
                                         for s in self._steps]},
                stages=tuple(self._done),
                tensors=dict(self._tensors),
                expected_tensors=tuple(expected),
                output=output,
                timing=dict(self._timing),
            )
        except TraceError as error:
            raise InferenceError(f"the engine's results do not form a valid trace: {error}") from error
        if self.finished:
            self._finished_trace = trace
            self._session._retain(trace)
        return trace


class InferenceSession:
    """Runs inputs through one engine and keeps the most recent finished traces."""

    def __init__(self, engine: InferenceEngine, *, preprocessing: Sequence[PreprocessStep] = (),
                 retain: int = DEFAULT_RETAIN,
                 max_trace_bytes: int = DEFAULT_MAX_TRACE_BYTES) -> None:
        if not isinstance(getattr(engine, "model", None), ModelSnapshot):
            raise TypeError("engine must have a ModelSnapshot as `model`")
        if isinstance(retain, bool) or not isinstance(retain, int) or retain < 0:
            raise ValueError("retain must be a non-negative integer")
        if isinstance(max_trace_bytes, bool) or not isinstance(max_trace_bytes, int) \
                or max_trace_bytes < 1:
            raise ValueError("max_trace_bytes must be a positive integer")
        for step in preprocessing:
            if not callable(getattr(step, "apply", None)) or not isinstance(
                    getattr(step, "name", None), str):
                raise TypeError(f"{step!r} is not a preprocessing step")
        self.engine = engine
        self.preprocessing = tuple(preprocessing)
        self.max_trace_bytes = max_trace_bytes
        self._history: collections.deque[InferenceTrace] = collections.deque(maxlen=retain)

    def run(self, sample: InputSample) -> InferenceTrace:
        """Instant mode: execute every stage and return the complete trace."""
        return StepRun(self, self._check(sample), "instant").run_all()

    def start(self, sample: InputSample) -> StepRun:
        """Step mode: nothing runs until `next()` is called."""
        return StepRun(self, self._check(sample), "step")

    def traces(self) -> tuple[InferenceTrace, ...]:
        """Finished traces, oldest first (at most `retain`)."""
        return tuple(self._history)

    def _retain(self, trace: InferenceTrace) -> None:
        if self._history.maxlen:
            self._history.append(trace)

    @staticmethod
    def _check(sample: InputSample) -> InputSample:
        if not isinstance(sample, InputSample):
            raise TypeError(f"expected an InputSample, got {type(sample).__name__}")
        return sample
