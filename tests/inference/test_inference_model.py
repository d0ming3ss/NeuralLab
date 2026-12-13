"""Model snapshots from checkpoints, model ids, dataset samples and derived contributions."""

import numpy as np
import pytest
from inference_helpers import make_input, make_model, make_params, run_trace

from nnlab.backends.numpy_reference import ReferenceEngine
from nnlab.inference import (
    InferenceSession,
    InputError,
    ModelError,
    TraceError,
    dataset_sample,
    load_model,
    neuron_contributions,
    snapshot_from_params,
    verify_trace,
)
from nnlab.training.checkpoint import read_checkpoint
from nnlab.training.errors import CheckpointError


def test_model_id_is_deterministic_and_sensitive_to_every_bit():
    a = make_model(seed=1)
    assert a.model_id == make_model(seed=1).model_id
    assert a.model_id.startswith("sha256:") and len(a.model_id) == 71
    params = make_params(seed=1)
    flipped = params["W2"].copy()
    flipped.view(np.uint32)[0, 0] ^= 1
    params["W2"] = flipped
    assert snapshot_from_params(params, provenance={}).model_id != a.model_id
    assert make_model(seed=1, dtype=np.float64).model_id != a.model_id
    # provenance does not change the identity of the weights
    assert snapshot_from_params(make_params(seed=1), provenance={"other": 1}).model_id == a.model_id


def test_snapshot_params_are_read_only_copies():
    params = make_params()
    model = snapshot_from_params(params, provenance={})
    params["W1"][0, 0] = 123
    assert model.params["W1"][0, 0] != 123
    with pytest.raises(TypeError):
        model.params["W1"] = None


@pytest.mark.parametrize("change", [
    lambda p: p.pop("b2"),
    lambda p: p.update(W2=p["W2"][:3]),
    lambda p: p.update(b1=p["b1"][:2]),
    lambda p: p.update(W1=p["W1"].astype(np.float64)),
    lambda p: p.update(W3=np.full_like(p["W3"], np.nan)),
    lambda p: p.update(W1=p["W1"].astype(np.int32)),
])
def test_invalid_parameters_are_rejected(change):
    params = make_params()
    change(params)
    with pytest.raises(ModelError):
        snapshot_from_params(params, provenance={})


def test_load_model_from_a_real_run(trained_run):
    best = load_model(trained_run)
    latest = load_model(trained_run, kind="latest")
    checkpoint = read_checkpoint(trained_run / "checkpoints" / "best.npz")
    assert best.layer_sizes == (4, 8, 3)
    assert set(best.params) == {"W1", "b1", "W2", "b2"}  # optimizer state dropped
    for name, array in best.params.items():
        assert array.tobytes() == checkpoint.state.arrays[f"model.{name}"].tobytes()
    assert best.provenance["run_id"] == checkpoint.run_id
    assert best.provenance["checkpoint"] == "best"
    assert best.provenance["epoch"] == checkpoint.epochs_completed
    assert best.provenance["dataset_fingerprint"] == checkpoint.dataset_fingerprint
    assert latest.provenance["checkpoint"] == "latest"
    assert load_model(trained_run / "checkpoints" / "best.npz").model_id == best.model_id
    with pytest.raises(ModelError):
        load_model(trained_run, kind="newest")


def test_a_damaged_checkpoint_is_rejected(trained_run, tmp_path):
    damaged = tmp_path / "best.npz"
    data = bytearray((trained_run / "checkpoints" / "best.npz").read_bytes())
    data[len(data) // 2] ^= 0xFF
    damaged.write_bytes(bytes(data))
    with pytest.raises(CheckpointError):
        load_model(damaged)


def test_dataset_samples_are_regenerated_and_checked(trained_run):
    model = load_model(trained_run)
    fingerprint = model.provenance["dataset_fingerprint"]
    sample = dataset_sample(model.source_config, "val", 2, expected_fingerprint=fingerprint)
    assert sample.x.shape == (1, 4)
    assert sample.source["split"] == "val" and sample.source["index"] == 2
    assert sample.source["dataset_fingerprint"] == fingerprint
    assert isinstance(sample.label, int)
    again = dataset_sample(model.source_config, "val", 2)
    assert again.x.tobytes() == sample.x.tobytes()
    with pytest.raises(InputError, match="fingerprint"):
        dataset_sample(model.source_config, "val", 2, expected_fingerprint="sha256:" + "0" * 64)
    for split, index in (("val", -1), ("val", 10**6), ("val", 1.0), ("holdout", 0)):
        with pytest.raises(InputError):
            dataset_sample(model.source_config, split, index)


def test_real_run_trace_verifies(trained_run):
    model = load_model(trained_run)
    session = InferenceSession(ReferenceEngine(model))
    for index in range(5):
        trace = session.run(dataset_sample(model.source_config, "test", index))
        assert verify_trace(trace, model).passed
        assert trace.input["source"]["label"] is not None


# --- derived contributions ---------------------------------------------------------


@pytest.mark.parametrize("layer, neuron", [(1, 0), (2, 4), (3, 3)])
def test_contributions_reproduce_the_observed_pre_activation(layer, neuron):
    trace, model, _ = run_trace(sample=make_input(n=2))
    result = neuron_contributions(trace, model, layer, neuron, sample=1)
    a = trace.values(f"a{layer - 1}")[1]
    w = model.params[f"W{layer}"][:, neuron]
    assert result.record.data.tobytes() == (a * w).tobytes()
    assert result.record.availability == "derived"
    assert result.record.sources == (f"a{layer - 1}", f"W{layer}")
    assert result.observed == float(trace.values(f"z{layer}")[1, neuron])
    assert abs(result.residual) < 1e-5 * (np.abs(a * w).sum() + abs(result.bias) + 1)
    extended = trace.with_tensor(result.record)
    assert extended.tensor(result.record.id).formula == result.record.formula


def test_contributions_reject_foreign_models_and_bad_indices():
    trace, model, _ = run_trace()
    with pytest.raises(TraceError):
        neuron_contributions(trace, make_model(seed=9), 1, 0)
    for layer, neuron in ((0, 0), (4, 0), (1, 9), (1, -1)):
        with pytest.raises(ValueError):
            neuron_contributions(trace, model, layer, neuron)
    with pytest.raises(ValueError):
        neuron_contributions(trace, model, 1, 0, sample=1)
