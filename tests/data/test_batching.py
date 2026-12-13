import numpy as np
import pytest

from nnlab.data import DataError, Split, epoch_order, evaluation_batches, training_batches
from nnlab.training.seeding import RandomStreams

STREAMS = RandomStreams(seed=11, data_seed=22)


@pytest.fixture
def split():
    # Row i is (i, i) with label i % 3, so batches show which samples they hold.
    rows = np.arange(23)
    return Split(np.repeat(rows[:, None], 2, axis=1).astype(np.float32), rows % 3, rows)


def train(split, batch_size, epoch=1, **kwargs):
    return list(training_batches(split, batch_size, epoch=epoch, streams=STREAMS, **kwargs))


def sample_ids(batches):
    return [int(v) for X, _ in batches for v in X[:, 0]]


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("batch_size", [1, 5, 22, 23, 100])
def test_every_sample_exactly_once(split, batch_size, shuffle):
    for batches in (train(split, batch_size, shuffle=shuffle),
                    list(evaluation_batches(split, batch_size))):
        assert sorted(sample_ids(batches)) == list(range(23))
        full, rest = divmod(23, batch_size)
        assert [len(y) for _, y in batches] == [batch_size] * full + ([rest] if rest else [])
        for X, y in batches:
            np.testing.assert_array_equal(y, X[:, 0].astype(np.int64) % 3)
            np.testing.assert_array_equal(X[:, 0], X[:, 1])


def test_unshuffled_and_evaluation_keep_stored_order(split):
    assert sample_ids(train(split, 5, shuffle=False)) == list(range(23))
    assert sample_ids(evaluation_batches(split, 5)) == list(range(23))


def test_shuffle_uses_the_epoch_stream(split):
    expected = STREAMS.shuffle(4).permutation(23).tolist()
    assert sample_ids(train(split, 5, epoch=4)) == expected
    assert epoch_order(23, epoch=4, streams=STREAMS).tolist() == expected
    assert sample_ids(train(split, 7, epoch=4)) == expected  # batch size does not reorder
    assert expected != list(range(23))


def test_epoch_orders_are_independent(split):
    third = sample_ids(train(split, 5, epoch=3))
    first = sample_ids(train(split, 5, epoch=1))
    # An unfinished epoch iterator must not disturb another one.
    partial = training_batches(split, 5, epoch=2, streams=STREAMS)
    next(partial)
    assert sample_ids(train(split, 5, epoch=3)) == third
    assert sample_ids(train(split, 5, epoch=1)) == first
    assert first != third


def test_order_follows_the_training_seed_not_the_data_seed(split):
    def order(seed, data_seed):
        streams = RandomStreams(seed=seed, data_seed=data_seed)
        return sample_ids(training_batches(split, 5, epoch=1, streams=streams))

    assert order(11, 22) == order(11, 99)
    assert order(11, 22) != order(12, 22)


def test_drop_last(split):
    batches = train(split, 5, drop_last=True)
    assert [len(y) for _, y in batches] == [5, 5, 5, 5]
    assert sample_ids(batches) == sample_ids(train(split, 5))[:20]
    assert len(train(split, 23, drop_last=True)) == 1


@pytest.mark.parametrize("shuffle", [True, False])
def test_training_batches_are_copies(split, shuffle):
    before = split.X.copy(), split.y.copy()
    for X, y in training_batches(split, 5, epoch=1, streams=STREAMS, shuffle=shuffle):
        assert X.flags.writeable and y.flags.writeable
        assert not np.shares_memory(X, split.X) and not np.shares_memory(y, split.y)
        X[:] = -1
        y[:] = -1
    np.testing.assert_array_equal(split.X, before[0])
    np.testing.assert_array_equal(split.y, before[1])


def test_evaluation_batches_are_read_only(split):
    for X, y in evaluation_batches(split, 5):
        for array in (X, y):
            assert not array.flags.writeable
            with pytest.raises(ValueError):
                array[0] = 0
            with pytest.raises(ValueError):
                array.flags.writeable = True


@pytest.mark.parametrize("batch_size", [0, -1, 2.5, True, None])
def test_invalid_batch_size_fails_at_the_call(split, batch_size):
    # No `next()`: the error must not wait for the first batch.
    with pytest.raises(DataError, match="batch_size"):
        training_batches(split, batch_size, epoch=1, streams=STREAMS)
    with pytest.raises(DataError, match="batch_size"):
        evaluation_batches(split, batch_size)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"epoch": 0}, "epoch"),
        ({"epoch": 1.0}, "epoch"),
        ({"epoch": 0, "shuffle": False}, "epoch"),
        ({"shuffle": 1}, "shuffle"),
        ({"drop_last": "no"}, "drop_last"),
        ({"drop_last": True, "batch_size": 24}, "would leave no batch"),
    ],
)
def test_invalid_training_arguments(split, kwargs, message):
    values = {"batch_size": 5, "epoch": 1, "streams": STREAMS, **kwargs}
    with pytest.raises(DataError, match=message):
        training_batches(split, **values)


def test_empty_data_cannot_be_batched():
    with pytest.raises(DataError, match="N, D >= 1"):
        Split(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    with pytest.raises(DataError, match="num_samples"):
        epoch_order(0, epoch=1, streams=STREAMS)
    with pytest.raises(DataError, match="must be a Split"):
        evaluation_batches((np.zeros((0, 2)), np.zeros(0)), 4)
