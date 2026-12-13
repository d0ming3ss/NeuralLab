"""`InferenceTrace` v1: the record of one real inference execution (D19).

A trace is a document: model identity, backend, input and preprocessing,
ordered stages, and every tensor the run produced or could not expose.

Availability of a tensor (`Availability`):
- observed     produced by the executing backend in this run; data stored
- parameter    a weight or bias of the model; referenced by name through the
               model_id, never copied into a trace (no data)
- derived      computed after the run from observed values by a named formula
               (`formula`, `sources`); data stored; never presented as a model output
- unavailable  the backend did not expose it; `reason` required; no data

Construction validates everything and copies arrays into read-only,
C-ordered arrays, so a trace shares no memory with the engine that made it.
A trace is immutable; `with_tensor` returns a new trace.

A trace is `complete` when every tensor in `expected_tensors` is present. An
incomplete trace (a step-by-step run that was not finished) only holds what was
actually executed; nothing is filled in.
"""

import dataclasses
import math
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

import numpy as np

TRACE_FORMAT: Final = "nnlab-inference-trace"
TRACE_VERSION: Final = 1

OBSERVED: Final = "observed"
PARAMETER: Final = "parameter"
DERIVED: Final = "derived"
UNAVAILABLE: Final = "unavailable"
AVAILABILITY: Final = (OBSERVED, PARAMETER, DERIVED, UNAVAILABLE)
WITH_DATA: Final = frozenset({OBSERVED, DERIVED})

ROLES: Final = ("input", "preprocessed", "model_input", "pre_activation", "activation",
                "logits", "probabilities", "prediction", "ranking", "parameter", "derived")
STAGE_KINDS: Final = ("input", "preprocess", "model_input", "linear", "relu", "postprocess")
MODES: Final = ("instant", "step")
EVIDENCE_LEVELS: Final = ("none", "requested", "planned", "profiled")
DTYPES: Final = frozenset({"float16", "float32", "float64", "uint8", "int64"})

_ID: Final = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{0,63}")
_MAX_DEPTH: Final = 16


class TraceError(ValueError):
    """A trace, tensor record or stage is malformed or inconsistent."""


# --- frozen JSON data -------------------------------------------------------------


def freeze(value: Any, name: str = "value", depth: int = 0) -> Any:
    """An immutable copy of JSON data: read-only mappings, tuples, finite floats."""
    if depth > _MAX_DEPTH:
        raise TraceError(f"{name} is nested more than {_MAX_DEPTH} levels deep")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            raise TraceError(f"{name} must be finite, got {value}")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TraceError(f"{name} has a non-string key {key!r}")
            result[key] = freeze(item, f"{name}.{key}", depth + 1)
        return MappingProxyType(result)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item, f"{name}[{i}]", depth + 1) for i, item in enumerate(value))
    raise TraceError(f"{name} holds a {type(value).__name__}, which is not JSON data")


def thaw(value: Any) -> Any:
    """Plain dicts and lists from frozen JSON data."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


def _check_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise TraceError(f"{name} must match {_ID.pattern}, got {value!r}")
    return value


def _check_ids(values: Any, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TraceError(f"{name} must be a sequence of ids")
    return tuple(_check_id(v, f"{name}[{i}]") for i, v in enumerate(values))


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceError(f"{name} must be a non-empty string")
    return value


def summarize(array: np.ndarray) -> Mapping[str, Any]:
    """min, max, mean and positive count in float64, or the count of non-finite values."""
    values = np.asarray(array, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.all():
        return freeze({"nonfinite": int((~finite).sum())})
    return freeze({
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "positive": int((values > 0).sum()),
    })


# --- tensors ----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class TensorRecord:
    """One tensor of a trace. See the module notes for the availability rules."""

    id: str
    role: str
    availability: str
    shape: tuple[int, ...] | None
    dtype: str | None
    data: np.ndarray | None = None
    reason: str | None = None
    parameter: str | None = None
    formula: str | None = None
    sources: tuple[str, ...] = ()
    summary: Mapping[str, Any] | None = dataclasses.field(default=None, init=False)

    def __post_init__(self) -> None:
        set_ = lambda key, value: object.__setattr__(self, key, value)  # noqa: E731
        _check_id(self.id, "tensor id")
        if self.role not in ROLES:
            raise TraceError(f"tensor {self.id!r}: unknown role {self.role!r}")
        if self.availability not in AVAILABILITY:
            raise TraceError(f"tensor {self.id!r}: unknown availability {self.availability!r}")
        name = f"tensor {self.id!r}"

        if self.availability in WITH_DATA:
            data = self.data
            if not isinstance(data, np.ndarray):
                raise TraceError(f"{name} is {self.availability} and needs data")
            if data.dtype.name not in DTYPES:
                raise TraceError(f"{name} has unsupported dtype {data.dtype}")
            if data.dtype.byteorder == ">":
                raise TraceError(f"{name} must be native/little-endian")
            copy = np.array(data, copy=True, order="C")
            copy.flags.writeable = False
            set_("data", copy)
            shape, dtype = tuple(int(n) for n in copy.shape), copy.dtype.name
            if self.shape is not None and tuple(self.shape) != shape:
                raise TraceError(f"{name}: shape {tuple(self.shape)} does not match data {shape}")
            if self.dtype is not None and self.dtype != dtype:
                raise TraceError(f"{name}: dtype {self.dtype} does not match data {dtype}")
            set_("shape", shape)
            set_("dtype", dtype)
            set_("summary", summarize(copy))
            if self.reason is not None or self.parameter is not None:
                raise TraceError(f"{name} with data must have no reason and no parameter")
        else:
            if self.data is not None:
                raise TraceError(f"{name} is {self.availability} and must not carry data")
            if self.shape is not None:
                shape = tuple(self.shape)
                if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0
                       for n in shape):
                    raise TraceError(f"{name}: invalid shape {self.shape!r}")
                set_("shape", tuple(int(n) for n in shape))
            if self.dtype is not None and self.dtype not in DTYPES:
                raise TraceError(f"{name} has unsupported dtype {self.dtype}")

        if self.availability == PARAMETER:
            if self.role != "parameter" or not isinstance(self.parameter, str) \
                    or not re.fullmatch(r"[Wb][1-9][0-9]*", self.parameter):
                raise TraceError(f"{name} must name a parameter W<l> or b<l> with role 'parameter'")
            if self.shape is None or self.dtype is None or self.reason is not None:
                raise TraceError(f"{name}: a parameter needs shape and dtype and no reason")
        elif self.role == "parameter":
            raise TraceError(f"{name}: role 'parameter' requires availability 'parameter'")

        if self.availability == UNAVAILABLE:
            set_("reason", _text(self.reason, f"{name}.reason"))
            if self.parameter is not None:
                raise TraceError(f"{name} is unavailable and cannot name a parameter")

        if self.availability == DERIVED:
            if self.role != "derived":
                raise TraceError(f"{name}: derived tensors have role 'derived'")
            set_("formula", _text(self.formula, f"{name}.formula"))
            set_("sources", _check_ids(self.sources, f"{name}.sources"))
            if not self.sources:
                raise TraceError(f"{name}: a derived tensor needs its sources")
        else:
            if self.role == "derived":
                raise TraceError(f"{name}: role 'derived' requires availability 'derived'")
            if self.formula is not None or self.sources:
                raise TraceError(f"{name}: only derived tensors have a formula and sources")

    @property
    def nbytes(self) -> int:
        return 0 if self.data is None else int(self.data.nbytes)


# --- stages -----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class Stage:
    """One computation step. `duration_ns` is None when it was not measured on its own;
    `note` then says why (e.g. the model ran in a single pass)."""

    id: str
    kind: str
    layer: int | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    duration_ns: int | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        _check_id(self.id, "stage id")
        if self.kind not in STAGE_KINDS:
            raise TraceError(f"stage {self.id!r}: unknown kind {self.kind!r}")
        if self.layer is not None and (isinstance(self.layer, bool)
                                       or not isinstance(self.layer, int) or self.layer < 1):
            raise TraceError(f"stage {self.id!r}: layer must be a positive integer or None")
        object.__setattr__(self, "inputs", _check_ids(self.inputs, f"stage {self.id!r} inputs"))
        object.__setattr__(self, "outputs", _check_ids(self.outputs, f"stage {self.id!r} outputs"))
        if not self.outputs:
            raise TraceError(f"stage {self.id!r} has no outputs")
        if self.duration_ns is not None and (isinstance(self.duration_ns, bool)
                                             or not isinstance(self.duration_ns, int)
                                             or self.duration_ns < 0):
            raise TraceError(f"stage {self.id!r}: duration_ns must be a non-negative integer")
        if self.note is not None:
            _text(self.note, f"stage {self.id!r} note")

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "layer": self.layer,
                "inputs": list(self.inputs), "outputs": list(self.outputs),
                "duration_ns": self.duration_ns, "note": self.note}


# --- the trace --------------------------------------------------------------------

OUTPUT_ROLES: Final = MappingProxyType({
    "logits": "logits", "probabilities": "probabilities",
    "prediction": "prediction", "ranking": "ranking",
})


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class InferenceTrace:
    """One inference execution. JSON-like fields are frozen; tensors are TensorRecords."""

    trace_id: str
    created: str
    mode: str
    complete: bool
    model: Mapping[str, Any]
    backend: Mapping[str, Any]
    input: Mapping[str, Any]
    stages: tuple[Stage, ...]
    tensors: Mapping[str, TensorRecord]
    expected_tensors: tuple[str, ...]
    output: Mapping[str, Any]
    timing: Mapping[str, Any]

    def __post_init__(self) -> None:
        set_ = lambda key, value: object.__setattr__(self, key, value)  # noqa: E731
        if not isinstance(self.trace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", self.trace_id):
            raise TraceError("trace_id must be 32 lowercase hex digits")
        _text(self.created, "created")
        if self.mode not in MODES:
            raise TraceError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not isinstance(self.complete, bool):
            raise TraceError("complete must be a bool")
        for key in ("model", "backend", "input", "output", "timing"):
            set_(key, freeze(getattr(self, key), key))
        _check_model(self.model)
        _check_backend(self.backend)
        _check_input(self.input)

        if not isinstance(self.tensors, Mapping):
            raise TraceError("tensors must be a mapping")
        tensors = {}
        for key, record in self.tensors.items():
            if not isinstance(record, TensorRecord) or record.id != key:
                raise TraceError(f"tensors[{key!r}] must be a TensorRecord with id {key!r}")
            tensors[key] = record
        set_("tensors", MappingProxyType(tensors))
        set_("expected_tensors", _check_ids(self.expected_tensors, "expected_tensors"))
        if len(set(self.expected_tensors)) != len(self.expected_tensors):
            raise TraceError("expected_tensors has duplicates")
        stages = tuple(self.stages)
        if not all(isinstance(s, Stage) for s in stages):
            raise TraceError("stages must be Stage objects")
        set_("stages", stages)
        self._check_graph()
        self._check_output()

    def _check_graph(self) -> None:
        ids = [s.id for s in self.stages]
        if len(set(ids)) != len(ids):
            raise TraceError("stage ids are not unique")
        produced: dict[str, str] = {}
        for stage in self.stages:
            for tensor in stage.inputs:
                if tensor not in self.tensors:
                    raise TraceError(f"stage {stage.id!r} reads unknown tensor {tensor!r}")
                if self.tensors[tensor].availability != PARAMETER and tensor not in produced:
                    raise TraceError(f"stage {stage.id!r} reads {tensor!r} before it is produced")
            for tensor in stage.outputs:
                if tensor not in self.tensors:
                    raise TraceError(f"stage {stage.id!r} writes unknown tensor {tensor!r}")
                if tensor in produced:
                    raise TraceError(f"tensor {tensor!r} is produced by two stages")
                record = self.tensors[tensor]
                if record.availability in (PARAMETER, DERIVED):
                    raise TraceError(f"stage {stage.id!r} cannot produce {record.availability} "
                                     f"tensor {tensor!r}")
                produced[tensor] = stage.id
        for key, record in self.tensors.items():
            if record.availability in (OBSERVED, UNAVAILABLE) and key not in produced:
                raise TraceError(f"tensor {key!r} is not produced by any stage")
            if record.availability == DERIVED:
                for source in record.sources:
                    if source not in self.tensors:
                        raise TraceError(f"derived tensor {key!r} uses unknown source {source!r}")
        expected = set(self.expected_tensors)
        unexpected = [k for k, r in self.tensors.items()
                      if r.availability != DERIVED and k not in expected]
        if unexpected:
            raise TraceError(f"tensors not in expected_tensors: {sorted(unexpected)}")
        missing = expected - set(self.tensors)
        if self.complete and missing:
            raise TraceError(f"a complete trace lacks expected tensors {sorted(missing)}")
        if not self.complete and not missing:
            raise TraceError("a trace with every expected tensor must be marked complete")

    def _check_output(self) -> None:
        keys = set(self.output)
        if keys != set(OUTPUT_ROLES):
            raise TraceError(f"output must have keys {sorted(OUTPUT_ROLES)}, got {sorted(keys)}")
        for key, role in OUTPUT_ROLES.items():
            tensor = self.output[key]
            if tensor is None:
                if self.complete:
                    raise TraceError(f"a complete trace needs output {key!r}")
                continue
            if tensor not in self.tensors or self.tensors[tensor].role != role:
                raise TraceError(f"output {key!r} must name a tensor with role {role!r}")

    # --- access ---------------------------------------------------------------

    def tensor(self, tensor_id: str) -> TensorRecord:
        try:
            return self.tensors[tensor_id]
        except KeyError:
            raise KeyError(f"trace has no tensor {tensor_id!r}") from None

    def values(self, tensor_id: str) -> np.ndarray:
        """The stored data of a tensor; raises if the tensor has none."""
        record = self.tensor(tensor_id)
        if record.data is None:
            raise LookupError(f"tensor {tensor_id!r} is {record.availability}"
                              + (f": {record.reason}" if record.reason else ""))
        return record.data

    @property
    def model_id(self) -> str:
        return self.model["model_id"]

    @property
    def nbytes(self) -> int:
        return sum(record.nbytes for record in self.tensors.values())

    @property
    def predicted_class(self) -> int | None:
        """The predicted class of the first sample, or None for an incomplete trace."""
        tensor = self.output["prediction"]
        return None if tensor is None else int(self.values(tensor)[0])

    def with_tensor(self, record: TensorRecord) -> "InferenceTrace":
        """A new trace with one more derived tensor."""
        if not isinstance(record, TensorRecord) or record.availability != DERIVED:
            raise TraceError("only derived tensors can be added to a finished trace")
        if record.id in self.tensors:
            raise TraceError(f"trace already has a tensor {record.id!r}")
        tensors = dict(self.tensors)
        tensors[record.id] = record
        return dataclasses.replace(self, tensors=tensors)


def _keys(value: Mapping[str, Any], name: str, required: set[str], optional: set[str] = frozenset()):
    keys = set(value)
    if not required <= keys or not keys <= required | optional:
        raise TraceError(f"{name} must have keys {sorted(required)} (optional {sorted(optional)}), "
                         f"got {sorted(keys)}")


def _check_model(model: Mapping[str, Any]) -> None:
    _keys(model, "model", {"model_id", "spec", "provenance"})
    if not isinstance(model["model_id"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}",
                                                                   model["model_id"]):
        raise TraceError("model.model_id must be 'sha256:' followed by 64 hex digits")
    if not isinstance(model["spec"], Mapping) or not isinstance(model["provenance"], Mapping):
        raise TraceError("model.spec and model.provenance must be objects")


def _check_backend(backend: Mapping[str, Any]) -> None:
    _keys(backend, "backend", {"name", "precision", "versions", "function", "compute_units",
                               "device_evidence", "model_pass"})
    _text(backend["name"], "backend.name")
    _text(backend["precision"], "backend.precision")
    evidence = backend["device_evidence"]
    if not isinstance(evidence, Mapping):
        raise TraceError("backend.device_evidence must be an object")
    _keys(evidence, "backend.device_evidence", {"level", "detail"})
    if evidence["level"] not in EVIDENCE_LEVELS:
        raise TraceError(f"device_evidence.level must be one of {EVIDENCE_LEVELS}")
    _text(evidence["detail"], "backend.device_evidence.detail")
    if backend["model_pass"] not in ("single", "per_stage"):
        raise TraceError("backend.model_pass must be 'single' or 'per_stage'")


def _check_input(value: Mapping[str, Any]) -> None:
    _keys(value, "input", {"source", "preprocessing"})
    source = value["source"]
    if not isinstance(source, Mapping) or not isinstance(source.get("kind"), str):
        raise TraceError("input.source must be an object with a 'kind'")
    steps = value["preprocessing"]
    if not isinstance(steps, tuple) or not all(
            isinstance(s, Mapping) and set(s) == {"name", "params"} for s in steps):
        raise TraceError("input.preprocessing must be a list of {name, params}")
