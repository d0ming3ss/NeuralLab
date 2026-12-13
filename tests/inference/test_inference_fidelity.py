"""Trace values are the real values of the model's forward pass, and nothing changes."""

import numpy as np
import pytest
from inference_helpers import SIZES, make_input, make_model, make_params, run_trace

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import InferenceSession, verify_trace
from nnlab.numpy_nn import activations
from nnlab.numpy_nn.model import MLP


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 5])
def test_every_tensor_is_bit_identical_to_the_training_forward_pass(dtype, n):
    model = make_model(dtype=dtype)
    sample = make_input(n=n, dtype=dtype)
    trace, _, _ = run_trace(model, sample)
    mlp = MLP.from_params(make_params(dtype=dtype), dtype=dtype)
    mlp.forward(sample.x)
    inputs, pre = mlp._cache
    expected = {"a0": inputs[0], "z1": pre[0], "a1": inputs[1], "z2": pre[1], "a2": inputs[2],
                "z3": pre[2]}
    for key, array in expected.items():
        assert trace.values(key).dtype == dtype
        assert trace.values(key).tobytes() == array.tobytes(), key
    assert trace.values("z3").tobytes() == mlp.logits(sample.x).tobytes()
    assert np.array_equal(trace.values("prediction"), mlp.predict(sample.x))
    assert trace.values("probabilities").tobytes() == mlp.predict_proba(sample.x).tobytes()


def test_trace_passes_the_independent_float64_verification():
    trace, model, _ = run_trace(make_model(seed=4), make_input(n=7, seed=9))
    verification = verify_trace(trace, model)
    assert verification.passed
    assert not verification.unchecked
    assert {c.stage for c in verification.checks} == {
        "model.input", "L1.linear", "L1.relu", "L2.linear", "L2.relu", "L3.linear",
        "post.softmax", "post.argmax"}


def test_invariants_of_activations_and_outputs():
    trace, _, _ = run_trace(sample=make_input(n=4))
    for layer in (1, 2):
        assert np.array_equal(trace.values(f"a{layer}"), np.maximum(trace.values(f"z{layer}"), 0))
    probabilities = trace.values("probabilities")
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    logits = trace.values("z3")
    assert np.array_equal(trace.values("prediction"), logits.argmax(axis=1))
    ranking = trace.values("ranking")
    for row, order in zip(logits, ranking):
        assert sorted(order.tolist()) == list(range(SIZES[-1]))
        assert np.all(np.diff(row[order]) <= 0)
    assert trace.output == {"logits": "z3", "probabilities": "probabilities",
                            "prediction": "prediction", "ranking": "ranking"}


def test_ranking_breaks_ties_by_class_index():
    engine = ReferenceEngine(make_model())
    result = engine.postprocess(np.array([[1.0, 3.0, 3.0, 0.0]], dtype=np.float32))
    assert result["ranking"].tolist() == [[1, 2, 0, 3]]
    assert result["prediction"].tolist() == [1]


def test_softmax_is_the_math_core_softmax():
    engine = ReferenceEngine(make_model())
    logits = np.array([[1000.0, 0.0, -5.0, 2.0]], dtype=np.float32)
    assert engine.postprocess(logits)["probabilities"].tobytes() == activations.softmax(logits).tobytes()


def test_parameters_are_referenced_not_copied():
    trace, model, _ = run_trace()
    for name, array in model.params.items():
        record = trace.tensor(name)
        assert record.availability == "parameter"
        assert record.data is None
        assert record.shape == array.shape and record.dtype == array.dtype.name
    assert trace.nbytes < sum(a.nbytes for a in model.params.values())


def test_running_changes_no_parameter_and_no_global_random_state():
    model = make_model()
    before = {k: v.tobytes() for k, v in model.params.items()}
    state = np.random.get_state()[1].tobytes()
    engine = ReferenceEngine(model)
    session = InferenceSession(engine)
    session.run(make_input())
    session.start(make_input()).run_all()
    assert {k: v.tobytes() for k, v in model.params.items()} == before
    assert {k: v.tobytes() for k, v in engine._mlp.params.items()} == before
    assert np.random.get_state()[1].tobytes() == state


def test_snapshot_and_trace_arrays_are_read_only():
    trace, model, _ = run_trace()
    for array in model.params.values():
        with pytest.raises(ValueError):
            array[...] = 0
    for record in trace.tensors.values():
        if record.data is not None:
            with pytest.raises(ValueError):
                record.data[...] = 0


def test_trace_does_not_alias_the_callers_input():
    x = np.random.default_rng(0).standard_normal((1, SIZES[0])).astype(np.float32)
    from nnlab.inference import array_input
    sample = array_input(x)
    x[...] = 99
    trace, _, _ = run_trace(sample=sample)
    assert not np.any(trace.values("input") == 99)
    assert not np.shares_memory(trace.values("input"), sample.x)
    assert not np.shares_memory(trace.values("a0"), sample.x)
