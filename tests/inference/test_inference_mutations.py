"""Injected faults in an engine must be caught by `verify_trace`, at the stage where they occur.

Each faulty engine changes one thing about a correct ReferenceEngine. A
verification that let any of them pass would also let a broken Core ML export pass.
"""

import numpy as np
import pytest
from inference_helpers import make_input, make_model

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import InferenceSession, ModelPass, array_input, verify_trace
from nnlab.numpy_nn.model import MLP


class Faulty(ReferenceEngine):
    def mutate(self, tensors, x):
        raise NotImplementedError

    def run_model(self, x):
        result = super().run_model(x)
        tensors = {k: np.array(v, copy=True) for k, v in result.tensors.items()}
        self.mutate(tensors, x)
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=result.duration_ns)


def recompute(engine, tensors, start_layer, a):
    """Propagate from layer `start_layer` on with the correct math (keeps later layers consistent,
    so only the injected stage is wrong)."""
    params = engine.model.params
    last = engine.model.num_layers
    for layer in range(start_layer, last + 1):
        z = (a @ params[f"W{layer}"] + params[f"b{layer}"]).astype(a.dtype)
        tensors[f"z{layer}"] = z
        if layer < last:
            a = np.maximum(z, 0)
            tensors[f"a{layer}"] = a


class BiasDropped(Faulty):
    expected = "L2.linear"

    def mutate(self, tensors, x):
        tensors["z2"] = tensors["a1"] @ self.model.params["W2"]
        tensors["a2"] = np.maximum(tensors["z2"], 0)
        recompute(self, tensors, 3, tensors["a2"])


class WrongWeights(Faulty):
    expected = "L1.linear"

    def mutate(self, tensors, x):
        other = make_model(seed=77)
        tensors["z1"] = (tensors["a0"] @ other.params["W1"] + self.model.params["b1"]).astype(np.float32)
        tensors["a1"] = np.maximum(tensors["z1"], 0)
        recompute(self, tensors, 2, tensors["a1"])


class LayersSwapped(Faulty):
    """Reports layer 1's input as layer 2's input (wrong wiring)."""
    expected = "L2.linear"

    def mutate(self, tensors, x):
        tensors["a1"] = np.maximum(tensors["z1"], 0)[:, ::-1].copy()


class LeakyRelu(Faulty):
    expected = "L1.relu"

    def mutate(self, tensors, x):
        z = tensors["z1"]
        tensors["a1"] = np.where(z > 0, z, np.float32(0.01) * z)
        recompute(self, tensors, 2, tensors["a1"])


class StaleInput(Faulty):
    """Computes everything for a different input than the one it was given."""
    expected = "model.input"

    def mutate(self, tensors, x):
        other = MLP.from_params(dict(self.model.params)).forward_trace(x + np.float32(0.5))
        tensors["a0"] = other.inputs[0]
        tensors["z1"], tensors["a1"] = other.pre_activations[0], other.inputs[1]
        tensors["z2"], tensors["a2"] = other.pre_activations[1], other.inputs[2]
        tensors["z3"] = other.pre_activations[2]


class SmallLogitError(Faulty):
    """A shift far below what a viewer would notice, but far above rounding."""
    expected = "L3.linear"

    def mutate(self, tensors, x):
        tensors["z3"] = tensors["z3"] + np.float32(1e-3)


class SoftmaxWrongAxis(ReferenceEngine):
    expected = "post.softmax"

    def postprocess(self, logits):
        result = dict(super().postprocess(logits))
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        result["probabilities"] = e / e.sum(axis=0, keepdims=True)
        return result


class ArgmaxOfWrongTensor(ReferenceEngine):
    expected = "post.argmax"

    def postprocess(self, logits):
        result = dict(super().postprocess(logits))
        result["prediction"] = np.argmin(logits, axis=1).astype(np.int64)
        return result


@pytest.mark.parametrize("engine_class", [
    BiasDropped, WrongWeights, LayersSwapped, LeakyRelu, StaleInput, SmallLogitError,
    SoftmaxWrongAxis, ArgmaxOfWrongTensor,
], ids=lambda c: c.__name__)
def test_fault_is_detected_at_its_stage(engine_class):
    model = make_model(seed=2)
    trace = InferenceSession(engine_class(model)).run(make_input(n=6, seed=5))
    verification = verify_trace(trace, model)
    assert not verification.passed
    assert engine_class.expected in {c.stage for c in verification.failures}


def test_the_unmutated_engine_passes_on_many_inputs():
    model = make_model(seed=2)
    session = InferenceSession(ReferenceEngine(model))
    for seed in range(50):
        sample = make_input(n=3, seed=seed)
        assert verify_trace(session.run(sample), model).passed, seed


# --- reduced-precision engines (Phase 2C finding) ---------------------------------


class Float16Engine(ReferenceEngine):
    """Reports a0 rounded to float16 with exact ties rounded away from zero (as the
    Neural Engine does) or, with `bad=True`, off by one float16 ulp."""

    def __init__(self, model, bad=False):
        super().__init__(model)
        self.bad = bad

    def describe(self):
        return {**super().describe(), "precision": "float16"}

    def run_model(self, x):
        result = super().run_model(x)
        nearest = x.astype(np.float16)
        up = np.nextafter(nearest, np.float16(np.inf))
        tie = (up.astype(np.float64) - x) == (x - nearest.astype(np.float64))
        a0 = np.where(tie & (x > 0), up, nearest)
        if self.bad:
            a0 = np.nextafter(a0, np.float16(np.inf))
        tensors = dict(result.tensors)
        tensors["a0"] = a0.astype(np.float32)
        return ModelPass(tensors=tensors, unavailable={}, duration_ns=result.duration_ns)


def ties_input():
    x = np.full((1, 6), 0.18731689453125, np.float32)  # exactly between two float16 values
    return array_input(x)


def test_float16_input_with_ties_rounded_away_from_zero_passes():
    model = make_model(seed=2)
    trace = InferenceSession(Float16Engine(model)).run(ties_input())
    check = next(c for c in verify_trace(trace, model).checks if c.stage == "model.input")
    assert check.passed and "ties" in check.note


def test_float16_input_off_by_one_ulp_fails():
    model = make_model(seed=2)
    trace = InferenceSession(Float16Engine(model, bad=True)).run(ties_input())
    assert "model.input" in {c.stage for c in verify_trace(trace, model).failures}
