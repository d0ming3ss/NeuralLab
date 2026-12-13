"""`TensorRecord`, `Stage` and `InferenceTrace` reject everything the contract forbids."""

import dataclasses

import numpy as np
import pytest
from inference_helpers import run_trace

from nnlab.inference import InferenceTrace, Stage, TensorRecord, TraceError

F = np.zeros((1, 3), np.float32)


def record(**fields):
    base = dict(id="t", role="activation", availability="observed", shape=None, dtype=None, data=F)
    base.update(fields)
    return TensorRecord(**base)


def test_observed_record_copies_and_freezes_its_data():
    source = np.ones((1, 3), np.float32)
    r = record(data=source)
    source[...] = 5
    assert r.data.tolist() == [[1, 1, 1]]
    assert not r.data.flags.writeable
    assert r.shape == (1, 3) and r.dtype == "float32"
    assert r.summary == {"min": 1.0, "max": 1.0, "mean": 1.0, "positive": 3}


@pytest.mark.parametrize("fields", [
    dict(role="nonsense"),
    dict(availability="maybe"),
    dict(id="1bad"),
    dict(id="has space"),
    dict(data=None),                                         # observed without data
    dict(data=[[0.0]]),                                      # not an array
    dict(data=np.zeros(2, np.complex64)),                    # unsupported dtype
    dict(data=np.zeros(2, ">f4")),                           # big-endian
    dict(shape=(2, 3)),                                      # shape disagrees with data
    dict(dtype="float64"),                                   # dtype disagrees with data
    dict(reason="why"),                                      # observed with a reason
    dict(availability="unavailable"),                        # unavailable with data
    dict(availability="unavailable", data=None),             # unavailable without reason
    dict(availability="unavailable", data=None, reason="  "),
    dict(availability="parameter", data=None, role="parameter", shape=(3,), dtype="float32"),
    dict(availability="parameter", data=None, role="parameter", parameter="W1"),  # no shape
    dict(availability="parameter", data=None, role="activation", parameter="W1", shape=(3,),
         dtype="float32"),
    dict(role="parameter"),                                  # parameter role, observed
    dict(availability="derived", role="derived"),            # no formula / sources
    dict(availability="derived", role="derived", formula="x"),
    dict(availability="derived", role="activation", formula="x", sources=("a",)),
    dict(role="derived"),
    dict(formula="x"),
])
def test_invalid_records_are_rejected(fields):
    with pytest.raises(TraceError):
        record(**fields)


def test_valid_non_observed_records():
    unavailable = record(availability="unavailable", data=None, reason="hidden", shape=(1, 3))
    assert unavailable.data is None and unavailable.nbytes == 0
    parameter = record(id="W2", availability="parameter", role="parameter", data=None,
                       parameter="W2", shape=(3, 4), dtype="float32")
    assert parameter.summary is None
    derived = record(availability="derived", role="derived", formula="a*b", sources=["a1", "W2"])
    assert derived.sources == ("a1", "W2")


def test_summary_counts_non_finite_values_instead_of_hiding_them():
    r = record(data=np.array([[1.0, np.inf, np.nan]], np.float32))
    assert r.summary == {"nonfinite": 2}


@pytest.mark.parametrize("fields", [
    dict(kind="magic"), dict(layer=0), dict(layer=True), dict(outputs=()),
    dict(duration_ns=-1), dict(duration_ns=1.5), dict(note=""), dict(inputs="a0"),
])
def test_invalid_stages_are_rejected(fields):
    base = dict(id="s", kind="linear", layer=1, inputs=("a0",), outputs=("z1",))
    base.update(fields)
    with pytest.raises(TraceError):
        Stage(**base)


# --- whole traces -----------------------------------------------------------------


def rebuild(trace, **changes):
    fields = {f.name: getattr(trace, f.name) for f in dataclasses.fields(trace)}
    fields.update(changes)
    return InferenceTrace(**fields)


def test_a_valid_trace_rebuilds():
    trace, _, _ = run_trace()
    assert rebuild(trace).tensors.keys() == trace.tensors.keys()


def without(mapping, key):
    return {k: v for k, v in mapping.items() if k != key}


@pytest.mark.parametrize("change", [
    lambda t: dict(trace_id="XYZ"),
    lambda t: dict(mode="fast"),
    lambda t: dict(complete=1),
    lambda t: dict(tensors=without(t.tensors, "z2")),                        # missing, but complete
    lambda t: dict(complete=False),                                          # nothing missing
    lambda t: dict(expected_tensors=t.expected_tensors + ("extra",)),        # complete lies
    lambda t: dict(expected_tensors=tuple(x for x in t.expected_tensors if x != "a1")),
    lambda t: dict(expected_tensors=t.expected_tensors + ("a1",)),          # duplicate
    lambda t: dict(stages=t.stages + (t.stages[2],)),                        # duplicate stage
    lambda t: dict(stages=t.stages[1:]),                                     # input never produced
    lambda t: dict(stages=(t.stages[0], t.stages[2], t.stages[1]) + t.stages[3:]),  # read early
    lambda t: dict(stages=t.stages + (Stage(id="x", kind="relu", layer=1, inputs=(),
                                            outputs=("a1",)),)),            # produced twice
    lambda t: dict(stages=t.stages + (Stage(id="x", kind="relu", layer=1, inputs=("nope",),
                                            outputs=("a1",)),)),
    lambda t: dict(output={**t.output, "logits": "z2"}),                    # wrong role
    lambda t: dict(output={**t.output, "logits": None}),
    lambda t: dict(output=without(t.output, "ranking")),
    lambda t: dict(model={**t.model, "model_id": "md5:1"}),
    lambda t: dict(model={**t.model, "extra": 1}),
    lambda t: dict(backend={**t.backend, "device_evidence": {"level": "confirmed", "detail": "x"}}),
    lambda t: dict(backend={**t.backend, "model_pass": "magic"}),
    lambda t: dict(backend=without(t.backend, "precision")),
    lambda t: dict(input={**t.input, "source": {}}),
    lambda t: dict(timing={"x": float("nan")}),
    lambda t: dict(tensors={**t.tensors, "z1": t.tensors["z2"]}),             # id mismatch
])
def test_inconsistent_traces_are_rejected(change):
    trace, _, _ = run_trace()
    with pytest.raises(TraceError):
        rebuild(trace, **change(trace))


def test_with_tensor_adds_only_new_derived_tensors():
    trace, _, _ = run_trace()
    derived = record(id="d1", availability="derived", role="derived", formula="a1*2",
                     sources=("a1",))
    extended = trace.with_tensor(derived)
    assert "d1" in extended.tensors and "d1" not in trace.tensors
    with pytest.raises(TraceError):
        extended.with_tensor(derived)
    with pytest.raises(TraceError):
        trace.with_tensor(record(id="o1"))
    with pytest.raises(TraceError):
        trace.with_tensor(record(id="d2", availability="derived", role="derived", formula="f",
                                 sources=("missing",)))


def test_frozen_sections_cannot_be_modified():
    trace, _, _ = run_trace()
    with pytest.raises(TypeError):
        trace.model["model_id"] = "x"
    with pytest.raises(TypeError):
        trace.tensors["z1"] = None
    with pytest.raises(dataclasses.FrozenInstanceError):
        trace.complete = False
