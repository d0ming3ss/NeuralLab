"""Sessions: stage plan, instant and step modes, preprocessing, unavailable values, limits."""

import numpy as np
import pytest
from inference_helpers import SIZES, make_input, make_model, run_trace

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import (
    Flatten,
    InferenceError,
    InferenceSession,
    InputError,
    ModelPass,
    Normalize,
    ToFloat,
    TraceTooLargeError,
    array_input,
    verify_trace,
)

STAGES = ["input", "model.input", "L1.linear", "L1.relu", "L2.linear", "L2.relu", "L3.linear",
          "post.softmax", "post.argmax"]


def test_instant_mode_runs_the_planned_stages_in_order():
    trace, _, _ = run_trace()
    assert trace.mode == "instant" and trace.complete
    assert [s.id for s in trace.stages] == STAGES
    assert [s.layer for s in trace.stages if s.kind in ("linear", "relu")] == [1, 1, 2, 2, 3]
    linear = trace.stages[2]
    assert linear.inputs == ("a0", "W1", "b1") and linear.outputs == ("z1",)
    roles = {k: r.role for k, r in trace.tensors.items()}
    assert roles["z1"] == "pre_activation" and roles["a1"] == "activation"
    assert roles["z3"] == "logits" and roles["a0"] == "model_input"


def test_model_stages_say_they_came_from_one_pass():
    trace, _, _ = run_trace()
    assert trace.backend["model_pass"] == "single"
    for stage in trace.stages:
        if stage.kind in ("model_input", "linear", "relu"):
            assert stage.duration_ns is None and "single pass" in stage.note
    assert trace.timing["model_pass_ns"] > 0
    assert trace.backend["device_evidence"] == {"level": "none",
                                                "detail": "CPU, NumPy reference implementation"}


def test_step_mode_reveals_one_stage_at_a_time_and_matches_instant():
    model = make_model()
    sample = make_input(n=2)
    session = InferenceSession(ReferenceEngine(model))
    run = session.start(sample)
    assert run.trace().stages == () and not run.trace().complete
    seen = []
    while (stage := run.next()) is not None:
        seen.append(stage.id)
        partial = run.trace()
        assert [s.id for s in partial.stages] == seen
        for later in run.planned_stages[len(seen):]:
            for tensor in later.outputs:
                assert tensor not in partial.tensors
    assert seen == STAGES
    stepped = run.trace()
    assert stepped.complete and stepped.mode == "step"
    instant = session.run(sample)
    for key, record in instant.tensors.items():
        if record.data is not None:
            assert stepped.values(key).tobytes() == record.data.tobytes()
    assert run.next() is None


def test_an_unfinished_step_run_is_an_incomplete_trace_without_outputs():
    run = InferenceSession(ReferenceEngine(make_model())).start(make_input())
    for _ in range(4):
        run.next()
    trace = run.trace()
    assert not trace.complete
    assert trace.output == {"logits": None, "probabilities": None, "prediction": None,
                            "ranking": None}
    assert trace.predicted_class is None
    assert set(trace.expected_tensors) - set(trace.tensors) == {"z2", "a2", "z3", "probabilities",
                                                                "prediction", "ranking"}
    verification = verify_trace(trace, run._model)
    assert verification.passed  # what ran is correct; nothing unexecuted is claimed


def test_finished_traces_are_retained_up_to_the_limit():
    session = InferenceSession(ReferenceEngine(make_model()), retain=2)
    traces = [session.run(make_input(seed=s)) for s in range(3)]
    assert session.traces() == tuple(traces[1:])
    unfinished = session.start(make_input())
    unfinished.next()
    unfinished.trace()
    assert session.traces() == tuple(traces[1:])
    assert InferenceSession(ReferenceEngine(make_model()), retain=0).run(make_input()) is not None


def test_trace_ids_are_unique():
    session = InferenceSession(ReferenceEngine(make_model()))
    assert len({session.run(make_input()).trace_id for _ in range(20)}) == 20


def test_byte_limit_is_enforced():
    session = InferenceSession(ReferenceEngine(make_model()), max_trace_bytes=200)
    with pytest.raises(TraceTooLargeError):
        session.run(make_input(n=10))


def test_preprocessing_steps_are_stages_with_observed_outputs():
    model = make_model(sizes=(12, 5, 3))
    image = np.arange(24, dtype=np.uint8).reshape(2, 3, 4) * 10
    session = InferenceSession(ReferenceEngine(model),
                               preprocessing=[ToFloat(scale=1 / 255), Normalize(0.5, 0.25), Flatten()])
    trace = session.run(array_input(image, kind="drawing"))
    assert [s.id for s in trace.stages[:5]] == ["input", "pre.1", "pre.2", "pre.3", "model.input"]
    assert trace.values("input").dtype == np.uint8 and trace.values("input").shape == (2, 3, 4)
    scaled = image.astype(np.float32) * np.float32(1 / 255)
    assert trace.values("pre.1").tobytes() == scaled.tobytes()
    normalized = (scaled - np.float32(0.5)) / np.float32(0.25)
    assert trace.values("pre.2").tobytes() == normalized.tobytes()
    assert trace.values("pre.3").tobytes() == normalized.reshape(2, 12).tobytes()
    assert trace.tensor("pre.2").role == "preprocessed"
    assert all(s.duration_ns is not None for s in trace.stages[1:4])
    assert trace.input["preprocessing"] == (
        {"name": "to_float", "params": {"dtype": "float32", "scale": 1 / 255}},
        {"name": "normalize", "params": {"mean": 0.5, "std": 0.25}},
        {"name": "flatten", "params": {}})
    assert trace.input["source"]["kind"] == "drawing"
    assert verify_trace(trace, model).passed


def test_model_input_must_be_flat_and_float():
    model = make_model(sizes=(12, 5, 3))
    session = InferenceSession(ReferenceEngine(model))
    with pytest.raises(InputError, match="Flatten"):
        session.run(array_input(np.zeros((1, 3, 4), np.float32)))
    with pytest.raises(TypeError):  # the model rejects unscaled integer pixels
        session.run(array_input(np.zeros((1, 12), np.uint8)))
    with pytest.raises(InputError, match="ToFloat"):
        InferenceSession(ReferenceEngine(model), preprocessing=[Normalize(0, 1)]).run(
            array_input(np.zeros((1, 12), np.uint8)))


class HidesHidden(ReferenceEngine):
    """Like an accelerated backend that only exposes declared outputs."""

    def run_model(self, x):
        result = super().run_model(x)
        tensors = dict(result.tensors)
        reasons = {}
        for key in ("z1", "a1", "z2", "a2"):
            tensors[key] = None
            reasons[key] = "not a declared output of the compiled model"
        return ModelPass(tensors=tensors, unavailable=reasons, duration_ns=result.duration_ns)


def test_unavailable_values_are_recorded_with_reasons_and_never_filled():
    model = make_model()
    trace = InferenceSession(HidesHidden(model)).run(make_input())
    assert trace.complete
    for key in ("z1", "a1", "z2", "a2"):
        record = trace.tensor(key)
        assert record.availability == "unavailable" and record.data is None
        assert record.reason == "not a declared output of the compiled model"
        assert record.shape == (1, SIZES[int(key[1])])
        with pytest.raises(LookupError, match="not a declared output"):
            trace.values(key)
    verification = verify_trace(trace, model)
    assert {c.stage for c in verification.unchecked} == {
        "L1.linear", "L1.relu", "L2.linear", "L2.relu", "L3.linear"}
    assert verification.passed  # the checks that could run did pass


class NoReason(ReferenceEngine):
    def run_model(self, x):
        result = super().run_model(x)
        return ModelPass(tensors={**result.tensors, "z1": None}, unavailable={}, duration_ns=1)


class HidesLogits(ReferenceEngine):
    def run_model(self, x):
        result = super().run_model(x)
        return ModelPass(tensors={**result.tensors, "z3": None}, unavailable={"z3": "x"},
                         duration_ns=1)


class WrongShape(ReferenceEngine):
    def run_model(self, x):
        result = super().run_model(x)
        return ModelPass(tensors={**result.tensors, "z2": np.zeros((1, 2), np.float32)},
                         unavailable={}, duration_ns=1)


class MissingTensor(ReferenceEngine):
    def run_model(self, x):
        result = super().run_model(x)
        tensors = dict(result.tensors)
        del tensors["a2"]
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=1)


@pytest.mark.parametrize("engine_class", [NoReason, HidesLogits, WrongShape, MissingTensor],
                         ids=lambda c: c.__name__)
def test_engine_results_that_do_not_fit_the_plan_are_rejected(engine_class):
    with pytest.raises(InferenceError):
        InferenceSession(engine_class(make_model())).run(make_input())


def test_session_argument_checks():
    engine = ReferenceEngine(make_model())
    with pytest.raises(TypeError):
        InferenceSession(object())
    with pytest.raises(ValueError):
        InferenceSession(engine, retain=-1)
    with pytest.raises(ValueError):
        InferenceSession(engine, max_trace_bytes=0)
    with pytest.raises(TypeError):
        InferenceSession(engine, preprocessing=[object()])
    with pytest.raises(TypeError):
        InferenceSession(engine).run(np.zeros((1, 6), np.float32))
