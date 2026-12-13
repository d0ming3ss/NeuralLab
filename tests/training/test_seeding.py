import json

import numpy as np
import pytest

from nnlab.training import seeding
from nnlab.training.config import RunConfig
from nnlab.training.seeding import (
    NAMESPACE,
    SEED_SCHEME,
    STREAM_IDS,
    STREAM_ROOTS,
    RandomStreams,
    generator,
    seed_sequence,
)

# First three raw PCG64 outputs of each stream for seed = data_seed = 0. Raw
# outputs do not depend on Generator methods, whose streams NumPy may change
# between versions. A failure here means existing runs would no longer reproduce.
PINNED = {
    "data": [18043614522771207295, 8405668183017325377, 14969921143135310759],
    "split": [11201714331863227679, 17572874707650264352, 8274479367903760539],
    "init": [13700312050036566868, 7664960297967357189, 57858606129414701],
    "shuffle/1": [3284828924497071565, 12066170346113392232, 11083516297936963799],
    "shuffle/2": [4190406761326413526, 14877017027310777914, 18304480959935788496],
}


def raw(gen: np.random.Generator, n: int = 3) -> list[int]:
    return [int(v) for v in gen.bit_generator.random_raw(n)]


def all_streams(streams: RandomStreams, epochs=(1, 2)) -> dict[str, np.random.Generator]:
    result = {"data": streams.data(), "split": streams.split(), "init": streams.init()}
    result.update({f"shuffle/{e}": streams.shuffle(e) for e in epochs})
    return result


def test_documented_identifiers_and_roots():
    assert dict(STREAM_IDS) == {"data": 0, "split": 1, "init": 2, "shuffle": 3}
    assert dict(STREAM_ROOTS) == {
        "data": "data_seed", "split": "data_seed", "init": "seed", "shuffle": "seed",
    }
    assert SEED_SCHEME == "seedseq-spawnkey-v1" and NAMESPACE == 0x6E6E6C62


def test_tables_cannot_be_modified():
    with pytest.raises(TypeError):
        STREAM_IDS["data"] = 5


def test_streams_are_pinned():
    streams = RandomStreams(seed=0, data_seed=0)
    assert {name: raw(gen) for name, gen in all_streams(streams).items()} == PINNED


def test_stream_matches_its_documented_construction():
    expected = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(7, spawn_key=(NAMESPACE, 3, 4)))
    )
    actual = generator(7, "shuffle", 4)
    assert isinstance(actual.bit_generator, np.random.PCG64)
    assert raw(actual, 5) == raw(expected, 5)
    assert seed_sequence(7, "shuffle", 4).spawn_key == (NAMESPACE, 3, 4)


def test_equal_arguments_give_equal_fresh_generators():
    streams = RandomStreams(seed=123, data_seed=456)
    first, second = streams.data(), streams.data()
    assert first is not second
    assert raw(first, 100) == raw(second, 100)
    assert raw(RandomStreams(seed=123, data_seed=456).init(), 10) == raw(streams.init(), 10)


def test_streams_are_pairwise_distinct():
    streams = RandomStreams(seed=5, data_seed=5)
    outputs = {name: raw(gen, 64) for name, gen in all_streams(streams, range(1, 21)).items()}
    values = [v for out in outputs.values() for v in out]
    assert len(set(values)) == len(values), "two streams produced the same 64-bit output"


def test_shuffle_of_an_epoch_does_not_depend_on_earlier_epochs():
    streams = RandomStreams(seed=9, data_seed=9)
    expected = raw(streams.shuffle(5), 50)
    for epoch in range(1, 5):
        streams.shuffle(epoch).permutation(10_000)  # consume earlier epochs heavily
    streams.data().random(1000)
    assert raw(streams.shuffle(5), 50) == expected
    assert raw(RandomStreams(seed=9, data_seed=9).shuffle(5), 50) == expected


def test_data_streams_follow_data_seed_and_training_streams_follow_seed():
    base = RandomStreams(seed=1, data_seed=2)
    new_seed = RandomStreams(seed=3, data_seed=2)
    new_data_seed = RandomStreams(seed=1, data_seed=4)
    for name in ("data", "split"):
        assert raw(getattr(new_seed, name)()) == raw(getattr(base, name)())
        assert raw(getattr(new_data_seed, name)()) != raw(getattr(base, name)())
    for make in (lambda s: s.init(), lambda s: s.shuffle(1)):
        assert raw(make(new_data_seed)) == raw(make(base))
        assert raw(make(new_seed)) != raw(make(base))


def test_adding_a_stream_does_not_change_existing_streams(monkeypatch):
    monkeypatch.setattr(seeding, "STREAM_IDS", {**STREAM_IDS, "dropout": 4})
    monkeypatch.setattr(seeding, "STREAM_ROOTS", {**STREAM_ROOTS, "dropout": "seed"})
    streams = RandomStreams(seed=0, data_seed=0)
    assert {name: raw(gen) for name, gen in all_streams(streams).items()} == PINNED
    new = raw(generator(0, "dropout"))
    assert all(new != out for out in PINNED.values())


def test_namespace_separates_streams_from_plain_seeding():
    """`SeedSequence(seed).spawn(n)` and `default_rng(seed)`, e.g. `MLP(rng=seed)`, differ."""
    spawned = [raw(np.random.Generator(np.random.PCG64(child)))
               for child in np.random.SeedSequence(0).spawn(4)]
    plain = raw(np.random.default_rng(0))
    ours = [raw(generator(0, name)) for name in ("data", "split", "init", "shuffle")]
    for out in ours:
        assert out not in spawned and out != plain


def test_from_config_uses_resolved_data_seed():
    data = {
        "schema_version": 1, "seed": 11,
        "data": {"kind": "spirals", "num_samples": 300, "num_features": 2, "num_classes": 3,
                 "noise": 0.1},
        "model": {"layer_sizes": [2, 8, 3]},
        "optimizer": {"name": "sgd", "learning_rate": 0.1},
        "training": {"epochs": 1, "batch_size": 16},
    }
    assert RandomStreams.from_config(RunConfig.from_dict(data)) == RandomStreams(11, 11)
    data["data_seed"] = 12
    assert RandomStreams.from_config(RunConfig.from_dict(data)) == RandomStreams(11, 12)


def test_describe_is_json_serializable():
    record = RandomStreams(seed=1, data_seed=2).describe()
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert record["scheme"] == SEED_SCHEME and record["bit_generator"] == "PCG64"
    assert record["streams"]["shuffle"] == {"id": 3, "root": "seed"}
    assert (record["seed"], record["data_seed"]) == (1, 2)


def test_numpy_integer_seeds_are_accepted():
    assert RandomStreams(np.int64(3), np.uint32(4)) == RandomStreams(3, 4)
    assert type(RandomStreams(np.int64(3), 4).seed) is int


@pytest.mark.parametrize(
    "call, error",
    [
        (lambda: generator(-1, "data"), ValueError),
        (lambda: generator(True, "data"), TypeError),
        (lambda: generator(1.0, "data"), TypeError),
        (lambda: generator(1, "dropout"), ValueError),
        (lambda: generator(1, "shuffle", -1), ValueError),
        (lambda: generator(1, "shuffle", 1.5), TypeError),
        (lambda: RandomStreams(seed=-1, data_seed=0), ValueError),
        (lambda: RandomStreams(seed=0, data_seed=None), TypeError),
        (lambda: RandomStreams(0, 0).shuffle(0), ValueError),
        (lambda: RandomStreams(0, 0).shuffle(-2), ValueError),
        (lambda: RandomStreams(0, 0).shuffle(True), TypeError),
    ],
)
def test_invalid_arguments(call, error):
    with pytest.raises(error):
        call()


def test_unknown_stream_error_lists_known_streams():
    with pytest.raises(ValueError, match=r"known streams: \['data', 'init', 'shuffle', 'split'\]"):
        seed_sequence(0, "noise")
