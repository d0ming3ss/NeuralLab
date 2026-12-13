import copy
import dataclasses
import json

import numpy as np
import pytest

from nnlab.training.config import (
    CheckpointConfig,
    ConfigError,
    DataConfig,
    EarlyStoppingConfig,
    ModelConfig,
    OptimizerConfig,
    RunConfig,
    TrainingConfig,
    load_config,
)


def reference() -> dict:
    """A complete configuration as it would appear in a JSON file."""
    return {
        "schema_version": 1,
        "seed": 7,
        "data": {
            "kind": "gaussian_blobs",
            "num_samples": 600,
            "num_features": 20,
            "num_classes": 4,
            "noise": 1.0,
            "separation": 3.0,
        },
        "model": {"layer_sizes": [20, 16, 4]},
        "optimizer": {"name": "adam", "learning_rate": 0.01},
        "training": {"epochs": 10, "batch_size": 32},
    }


def build(**changes) -> RunConfig:
    """Reference config with dotted-path changes, e.g. build(**{"training.epochs": 3})."""
    data = reference()
    for path, value in changes.items():
        *parents, key = path.split(".")
        target = data
        for parent in parents:
            target = target.setdefault(parent, {})
        target[key] = value
    return RunConfig.from_dict(data)


def without(path: str) -> dict:
    data = reference()
    *parents, key = path.split(".")
    target = data
    for parent in parents:
        target = target[parent]
    del target[key]
    return data


# --- defaults and resolution ----------------------------------------------


def test_defaults_are_resolved_explicitly():
    config = RunConfig.from_dict(reference())
    assert config.data_seed == 7
    assert config.backend == "numpy" and config.run_name is None
    assert config.data.split_fractions == (0.7, 0.15, 0.15) and config.data.dtype == "float32"
    assert config.model.layer_sizes == (20, 16, 4) and config.model.dtype == "float32"
    assert (config.optimizer.beta1, config.optimizer.beta2, config.optimizer.eps) == (
        0.9, 0.999, 1e-8,
    )
    assert config.training == TrainingConfig(epochs=10, batch_size=32)
    assert config.training.eval_batch_size == 1024 and config.training.validate_every == 1
    assert config.training.validate_before_training and config.training.shuffle
    assert not config.training.drop_last
    assert config.early_stopping == EarlyStoppingConfig()
    assert config.early_stopping.patience is None and not config.early_stopping.enabled
    assert config.checkpoint == CheckpointConfig(root_dir="experiments/runs")


def test_data_seed_defaults_to_seed_and_can_differ():
    omitted = build()
    null = build(data_seed=None)
    equal = build(data_seed=7)
    assert omitted == null == equal
    assert omitted.config_hash() == null.config_hash() == equal.config_hash()
    different = build(data_seed=8)
    assert (different.seed, different.data_seed) == (7, 8)
    assert different.trajectory_hash() != omitted.trajectory_hash()


def test_sgd_keeps_no_adam_settings():
    config = build(**{"optimizer.name": "sgd"})
    assert (config.optimizer.beta1, config.optimizer.beta2, config.optimizer.eps) == (None,) * 3


def test_early_stopping_mode_follows_monitor():
    assert EarlyStoppingConfig(monitor="val_loss").mode == "min"
    assert EarlyStoppingConfig(monitor="val_accuracy", patience=3).mode == "max"
    assert EarlyStoppingConfig(patience=3).enabled


def test_normalization_makes_equal_settings_equal():
    """JSON lists become tuples, integers in float fields become floats, NumPy scalars plain."""
    a = build(**{"optimizer.learning_rate": 1, "data.noise": 1, "data.separation": 3})
    b = build(**{"optimizer.learning_rate": 1.0, "data.noise": np.float64(1.0),
                 "data.separation": 3.0, "training.epochs": np.int64(10)})
    assert a == b and a.config_hash() == b.config_hash()
    assert type(a.optimizer.learning_rate) is float and type(b.training.epochs) is int
    assert isinstance(a.model.layer_sizes, tuple) and isinstance(a.data.split_fractions, tuple)


def test_sections_are_frozen():
    config = build()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.seed = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.training.epochs = 1


def test_direct_construction_is_validated_like_json():
    with pytest.raises(ConfigError, match="training.epochs must be >= 1"):
        TrainingConfig(epochs=0, batch_size=1)
    with pytest.raises(ConfigError, match="data must be a DataConfig"):
        RunConfig(seed=0, data=reference()["data"], model=ModelConfig(layer_sizes=(20, 4)),
                  optimizer=OptimizerConfig(name="sgd", learning_rate=0.1),
                  training=TrainingConfig(epochs=1, batch_size=1))


# --- serialization --------------------------------------------------------


def test_dict_and_json_round_trips():
    config = build(run_name="blobs-1", **{"early_stopping.patience": 5,
                                          "checkpoint.root_dir": "runs/ü"})
    assert RunConfig.from_dict(config.to_dict()) == config
    assert RunConfig.from_json(config.to_json()) == config
    assert RunConfig.from_json(config.canonical_json()) == config
    assert json.loads(config.to_json()) == config.to_dict()


def test_to_dict_is_plain_json():
    data = build().to_dict()
    assert data["model"]["layer_sizes"] == [20, 16, 4]
    assert data["data"]["split_fractions"] == [0.7, 0.15, 0.15]
    assert data["data_seed"] == 7
    assert set(data) == {
        "schema_version", "seed", "data_seed", "backend", "run_name", "data", "model",
        "optimizer", "training", "early_stopping", "checkpoint",
    }


def test_load_config_reads_a_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(reference()), encoding="utf-8")
    assert load_config(path) == build()


# --- hashes ---------------------------------------------------------------

# Pinned so an accidental change to fields, defaults or serialization is noticed.
# Changing them is a deliberate schema change that invalidates resuming older runs.
REFERENCE_CANONICAL = (
    '{"backend":"numpy","checkpoint":{"enabled":true,"root_dir":"experiments/runs",'
    '"save_best":true,"save_latest":true},"data":{"dtype":"float32","kind":"gaussian_blobs",'
    '"noise":1.0,"num_classes":4,"num_features":20,"num_samples":600,"separation":3.0,'
    '"split_fractions":[0.7,0.15,0.15]},"data_seed":7,"early_stopping":{"min_delta":0.0,'
    '"monitor":"val_loss","patience":null},"model":{"dtype":"float32","layer_sizes":[20,16,4]},'
    '"optimizer":{"beta1":0.9,"beta2":0.999,"eps":1e-08,"learning_rate":0.01,"name":"adam"},'
    '"run_name":null,"schema_version":1,"seed":7,"training":{"batch_size":32,"drop_last":false,'
    '"epochs":10,"eval_batch_size":1024,"log_every_n_batches":1,"shuffle":true,'
    '"validate_before_training":true,"validate_every":1}}'
)
REFERENCE_CONFIG_HASH = "sha256:0879edb3a2d33cbe064eb89e392ef4f17aa14642a6886bcf8ef9f4ebc272513f"
REFERENCE_TRAJECTORY_HASH = (
    "sha256:cabd79be97fa749e40196441103b709d8096eb3894f5fda4c1550629773dde93"
)


def test_canonical_json_and_hashes_are_pinned():
    config = build()
    assert config.canonical_json() == REFERENCE_CANONICAL
    assert config.config_hash() == REFERENCE_CONFIG_HASH
    assert config.trajectory_hash() == REFERENCE_TRAJECTORY_HASH


def test_hash_ignores_key_order_and_whitespace():
    data = reference()
    reordered = json.loads(json.dumps(data, sort_keys=True))
    reordered = dict(reversed(list(reordered.items())))
    reordered["data"] = dict(reversed(list(reordered["data"].items())))
    spaced = json.dumps(reordered, indent=7)
    assert RunConfig.from_json(spaced).config_hash() == build().config_hash()


@pytest.mark.parametrize(
    "path, value",
    [
        ("training.epochs", 99),
        ("training.log_every_n_batches", 50),
        ("run_name", "renamed"),
        ("checkpoint.root_dir", "elsewhere/runs"),
    ],
)
def test_trajectory_hash_ignores_bookkeeping(path, value):
    base, changed = build(), build(**{path: value})
    assert changed.trajectory_hash() == base.trajectory_hash()
    assert changed.config_hash() != base.config_hash()


@pytest.mark.parametrize(
    "path, value",
    [
        ("seed", 8),
        ("data_seed", 8),
        ("data.num_samples", 601),
        ("data.noise", 1.5),
        ("data.separation", 2.0),
        ("data.split_fractions", [0.8, 0.1, 0.1]),
        ("data.dtype", "float64"),
        ("model.layer_sizes", [20, 32, 4]),
        ("model.dtype", "float64"),
        ("optimizer.learning_rate", 0.02),
        ("optimizer.beta1", 0.8),
        ("optimizer.beta2", 0.99),
        ("optimizer.eps", 1e-7),
        ("training.batch_size", 64),
        ("training.eval_batch_size", 64),
        ("training.shuffle", False),
        ("training.drop_last", True),
        ("training.validate_every", 2),
        ("training.validate_before_training", False),
        ("early_stopping.patience", 3),
        ("early_stopping.min_delta", 0.01),
        ("early_stopping.monitor", "val_accuracy"),
        ("checkpoint.enabled", False),
        ("checkpoint.save_latest", False),
        ("checkpoint.save_best", False),
    ],
)
def test_trajectory_hash_covers_everything_else(path, value):
    base, changed = build(), build(**{path: value})
    assert changed.trajectory_hash() != base.trajectory_hash()
    assert changed.config_hash() != base.config_hash()


def test_trajectory_hash_does_not_modify_the_config():
    config = build()
    before = copy.deepcopy(config.to_dict())
    config.trajectory_hash()
    assert config.to_dict() == before


# --- strict JSON ----------------------------------------------------------


@pytest.mark.parametrize("section", [None, "data", "model", "optimizer", "training"])
def test_unknown_keys_are_rejected_with_allowed_keys_listed(section):
    data = reference()
    (data if section is None else data[section])["learnig_rate"] = 0.1
    with pytest.raises(ConfigError, match=r"unknown key\(s\) 'learnig_rate'; allowed keys"):
        RunConfig.from_dict(data)


@pytest.mark.parametrize("section", ["early_stopping", "checkpoint"])
def test_unknown_keys_in_optional_sections_are_rejected(section):
    data = reference()
    data[section] = {"typo": 1}
    with pytest.raises(ConfigError, match=f"{section}: unknown key"):
        RunConfig.from_dict(data)


@pytest.mark.parametrize(
    "path",
    ["schema_version", "seed", "data", "model", "optimizer", "training",
     "data.kind", "data.num_samples", "data.noise", "model.layer_sizes",
     "optimizer.name", "optimizer.learning_rate", "training.epochs", "training.batch_size"],
)
def test_missing_required_keys_are_rejected(path):
    with pytest.raises(ConfigError, match="missing required key"):
        RunConfig.from_dict(without(path))


def test_duplicate_keys_are_rejected():
    text = json.dumps(reference())[:-1] + ', "seed": 8}'
    with pytest.raises(ConfigError, match="duplicate key 'seed'"):
        RunConfig.from_json(text)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_literals_are_rejected(literal):
    text = json.dumps(reference()).replace('"noise": 1.0', f'"noise": {literal}')
    with pytest.raises(ConfigError, match="not allowed"):
        RunConfig.from_json(text)


@pytest.mark.parametrize("text", ["", "{", "[1, 2]", "null", '"config"'])
def test_malformed_documents_are_rejected(text):
    with pytest.raises(ConfigError):
        RunConfig.from_json(text)


@pytest.mark.parametrize("section", ["data", "early_stopping", "checkpoint"])
def test_sections_must_be_objects(section):
    data = reference()
    data[section] = [1, 2]
    with pytest.raises(ConfigError, match=f"{section} must be a JSON object"):
        RunConfig.from_dict(data)


# --- invalid values -------------------------------------------------------


@pytest.mark.parametrize(
    "path, value, message",
    [
        ("schema_version", 2, "schema_version 2 is not supported"),
        ("schema_version", "1", "schema_version must be an integer"),
        ("seed", -1, "seed must be >= 0"),
        ("seed", 2**63, "seed must be <= "),
        ("seed", 1.0, "seed must be an integer"),
        ("seed", True, "seed must be an integer"),
        ("data_seed", -5, "data_seed must be >= 0"),
        ("backend", "torch", r"backend must be one of \['numpy'\]"),
        ("run_name", "", "run_name must be"),
        ("run_name", "a/b", "run_name must be"),
        ("run_name", "-lead", "run_name must be"),
        ("run_name", "x" * 65, "run_name must be"),
        ("data.kind", "cifar10", "data.kind must be one of"),
        ("data.num_samples", 3, "data.num_samples must be >= 4"),
        ("data.num_samples", 26, "the val split would get about 3.9 samples"),
        ("data.num_features", 0, "data.num_features must be >= 1"),
        ("data.num_classes", 1, "data.num_classes must be >= 2"),
        ("data.noise", -0.1, "data.noise must be >= 0"),
        ("data.noise", "1", "data.noise must be a number"),
        ("data.separation", 0, "data.separation must be > 0"),
        ("data.separation", None, "data.separation is required for gaussian_blobs"),
        ("data.split_fractions", [0.5, 0.5], "needs 3 values"),
        ("data.split_fractions", [0.6, 0.2, 0.3], "must sum to 1"),
        ("data.split_fractions", [1.0, 0.0, 0.0], r"split_fractions\[1\] must be > 0"),
        ("data.split_fractions", "0.7,0.15,0.15", "must be a list"),
        ("data.dtype", "float16", "data.dtype must be one of"),
        ("model.layer_sizes", [20], "at least an input and an output"),
        ("model.layer_sizes", [20, 0, 4], r"model.layer_sizes\[1\] must be >= 1"),
        ("model.layer_sizes", [784, 16, 4], r"layer_sizes\[0\] \(784\) must equal data.num_features"),
        ("model.layer_sizes", [20, 16, 10], r"layer_sizes\[-1\] \(10\) must equal data.num_classes"),
        ("model.dtype", "int32", "model.dtype must be one of"),
        ("optimizer.name", "rmsprop", "optimizer.name must be one of"),
        ("optimizer.learning_rate", 0, "optimizer.learning_rate must be > 0"),
        ("optimizer.learning_rate", -0.1, "optimizer.learning_rate must be > 0"),
        ("optimizer.learning_rate", 1e400, "must be finite"),  # the literal is already inf
        ("optimizer.beta1", 1.0, "optimizer.beta1 must be < 1"),
        ("optimizer.beta2", -0.1, "optimizer.beta2 must be >= 0"),
        ("optimizer.eps", 0, "optimizer.eps must be > 0"),
        ("training.epochs", 0, "training.epochs must be >= 1"),
        ("training.epochs", 10.0, "training.epochs must be an integer"),
        ("training.batch_size", 0, "training.batch_size must be >= 1"),
        ("training.eval_batch_size", -1, "training.eval_batch_size must be >= 1"),
        ("training.validate_every", 0, "training.validate_every must be >= 1"),
        ("training.log_every_n_batches", 0, "log_every_n_batches must be >= 1"),
        ("training.shuffle", 1, "training.shuffle must be true or false"),
        ("training.drop_last", "false", "training.drop_last must be true or false"),
        ("early_stopping.patience", 0, "early_stopping.patience must be >= 1"),
        ("early_stopping.min_delta", -0.01, "early_stopping.min_delta must be >= 0"),
        ("early_stopping.monitor", "train_loss", "early_stopping.monitor must be one of"),
        ("checkpoint.root_dir", "", "checkpoint.root_dir must be a non-empty string"),
        ("checkpoint.root_dir", "a\x00b", "must not contain NUL"),
        ("checkpoint.enabled", "yes", "checkpoint.enabled must be true or false"),
    ],
)
def test_invalid_values_are_reported_by_path(path, value, message):
    with pytest.raises(ConfigError, match=message):
        build(**{path: value})


def test_json_overflowing_number_is_rejected():
    text = json.dumps(reference()).replace('"learning_rate": 0.01', '"learning_rate": 1e400')
    with pytest.raises(ConfigError, match="learning_rate must be finite"):
        RunConfig.from_json(text)


def test_huge_integer_in_float_field_is_rejected():
    with pytest.raises(ConfigError, match="too large"):
        build(**{"data.noise": 10**400})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_python_floats_are_rejected(value):
    with pytest.raises(ConfigError, match="must be finite"):
        build(**{"optimizer.learning_rate": value})


def test_adam_settings_are_rejected_for_sgd():
    with pytest.raises(ConfigError, match="optimizer.beta1 is an Adam setting; omit it for sgd"):
        build(**{"optimizer.name": "sgd", "optimizer.beta1": 0.9})


def test_spirals_are_two_dimensional_without_separation():
    spirals = {"data.kind": "spirals", "data.num_features": 2, "data.separation": None,
               "model.layer_sizes": [2, 16, 4]}
    assert build(**spirals).data.separation is None
    with pytest.raises(ConfigError, match="data.num_features must be 2 for spirals"):
        build(**{**spirals, "data.num_features": 3, "model.layer_sizes": [3, 16, 4]})
    with pytest.raises(ConfigError, match="data.separation is not used by spirals"):
        build(**{**spirals, "data.separation": 1.0})


def test_error_hierarchy():
    from nnlab.training import errors

    assert issubclass(ConfigError, errors.TrainingError) and issubclass(ConfigError, ValueError)
    assert issubclass(errors.ResumeMismatchError, ValueError)
    assert issubclass(errors.NonFiniteError, ArithmeticError)
    for cls in (errors.ResumeMismatchError, errors.NonFiniteError, errors.CheckpointError):
        assert issubclass(cls, errors.TrainingError)


def test_beta_zero_is_accepted_like_the_adam_optimizer():
    assert build(**{"optimizer.beta1": 0.0}).optimizer.beta1 == 0.0
