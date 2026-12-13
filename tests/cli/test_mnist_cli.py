"""MNIST end to end through the entry points, on small synthetic MNIST-format files.

train (--data-dir) -> run directory -> infer (--data-dir) -> trace from raw pixels,
verified against the model; and the download command with a fake opener.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from mnist_fixture import TEST, TRAIN, VAL, use_layout, write_fake_mnist

import nnlab.fetch_mnist as fetch_cli
import nnlab.infer as infer_cli
import nnlab.train as train_cli
from nnlab.data import mnist
from nnlab.inference import dataset_input, load_model, read_trace, verify_trace

CONFIG = {
    "schema_version": 1, "seed": 3,
    "data": {"kind": "mnist"},
    "model": {"layer_sizes": [784, 16, 10]},
    "optimizer": {"name": "adam", "learning_rate": 0.001},
    "training": {"epochs": 2, "batch_size": 32},
}


def run(cli, *argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main([str(a) for a in argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def fake(tmp_path, monkeypatch):
    layout = write_fake_mnist(tmp_path / "raw")
    use_layout(monkeypatch, layout)
    return tmp_path / "raw"


def write_config(tmp_path: Path) -> Path:
    config = {**CONFIG, "checkpoint": {"root_dir": str(tmp_path / "runs")}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def train(tmp_path, data_dir) -> Path:
    code, _, err = run(train_cli, "--config", write_config(tmp_path), "--data-dir", data_dir,
                       "--quiet")
    assert code == 0, err
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir


def test_training_without_the_files_is_a_configuration_error(tmp_path):
    code, _, err = run(train_cli, "--config", write_config(tmp_path),
                       "--data-dir", tmp_path / "absent", "--quiet")
    assert code == train_cli.EXIT_CONFIG
    assert "data unavailable" in err and str(tmp_path) not in err
    assert not (tmp_path / "runs").exists()


def test_train_then_infer_traces_from_raw_pixels(tmp_path, fake):
    run_dir = train(tmp_path, fake)
    code, out, err = run(infer_cli, "--run", run_dir, "--data-dir", fake, "--split", "test",
                         "--index", 5, "--out", tmp_path / "traces", "--quiet")
    assert code == 0, err
    (bundle,) = (tmp_path / "traces").iterdir()  # printed paths are redacted
    trace = read_trace(bundle)
    model = load_model(run_dir)
    assert verify_trace(trace, model).passed

    raw = trace.values("input")
    assert raw.shape == (1, 28, 28) and raw.dtype == np.uint8
    images, labels = mnist.load_raw(fake)
    assert np.array_equal(raw[0], images[TRAIN + 5])  # test rows follow the training rows
    assert trace.input["source"]["source_row"] == TRAIN + 5
    assert trace.input["source"]["dataset"] == "mnist"
    assert [p["name"] for p in trace.input["preprocessing"]] == ["flatten", "to_float", "normalize"]
    assert [s.id for s in trace.stages][:5] == ["input", "pre.1", "pre.2", "pre.3",
                                                "model.input"]

    # a0 is exactly the row the model was trained and evaluated on
    given = dataset_input(model.source_config, "test", 5, data_dir=fake)
    from nnlab.data import build_dataset
    from nnlab.training.seeding import RandomStreams

    dataset = build_dataset(model.source_config.data,
                            RandomStreams.from_config(model.source_config), data_dir=fake)
    assert np.array_equal(trace.values("a0")[0], dataset.test.X[5])
    assert given.sample.label == int(labels[TRAIN + 5])


def test_infer_rejects_files_that_differ_from_the_training_data(tmp_path, fake, monkeypatch):
    run_dir = train(tmp_path, fake)
    other = write_fake_mnist(tmp_path / "other", seed=1)
    use_layout(monkeypatch, other)  # checksums of the other files: they verify
    code, _, err = run(infer_cli, "--run", run_dir, "--data-dir", tmp_path / "other",
                       "--split", "val", "--index", 0)
    assert code == infer_cli.EXIT_INPUT
    assert "does not match the model's dataset fingerprint" in err


def test_infer_reports_missing_files(tmp_path, fake):
    run_dir = train(tmp_path, fake)
    code, _, err = run(infer_cli, "--run", run_dir, "--data-dir", tmp_path / "absent")
    assert code == infer_cli.EXIT_INPUT and "does not exist" in err
    assert str(tmp_path) not in err


def test_split_sizes_of_the_fake_layout(fake):
    assert mnist.MNIST_LAYOUT.split_sizes == (TRAIN - VAL, VAL, TEST)


# --- download -------------------------------------------------------------------------


def serving(directory: Path, *, corrupt: str | None = None):
    requested = []

    def opener(url):
        assert url.startswith(fetch_cli.MIRROR)
        name = url.removeprefix(fetch_cli.MIRROR)
        requested.append(name)
        data = bytearray((directory / name).read_bytes())
        if name == corrupt:
            data[10] ^= 0xFF
        return io.BytesIO(bytes(data))

    return opener, requested


def test_fetch_downloads_and_verifies_every_file(tmp_path, fake):
    target = tmp_path / "fetched"
    opener, requested = serving(fake)
    assert fetch_cli.fetch(target, opener=opener, say=lambda _: None) == []
    assert requested == [f.name for f in mnist.MNIST_LAYOUT.files]
    mnist.verify_files(target)
    assert sorted(p.name for p in target.iterdir()) == sorted(requested)  # no temp files

    # a second run downloads nothing
    opener, requested = serving(fake)
    assert fetch_cli.fetch(target, opener=opener, say=lambda _: None) == [] and requested == []


def test_fetch_keeps_nothing_that_does_not_verify(tmp_path, fake):
    target = tmp_path / "fetched"
    bad = mnist.MNIST_LAYOUT.train_labels.name
    opener, _ = serving(fake, corrupt=bad)
    problems = fetch_cli.fetch(target, opener=opener, say=lambda _: None)
    assert len(problems) == 1 and bad in problems[0]
    assert not (target / bad).exists()
    assert sorted(p.name for p in target.iterdir()) == sorted(
        f.name for f in mnist.MNIST_LAYOUT.files if f.name != bad)


def test_fetch_never_overwrites_a_file_that_does_not_verify(tmp_path, fake):
    target = tmp_path / "fetched"
    target.mkdir()
    name = mnist.MNIST_LAYOUT.test_images.name
    (target / name).write_bytes(b"mine")
    opener, requested = serving(fake)
    problems = fetch_cli.fetch(target, opener=opener, say=lambda _: None)
    assert problems == [f"{name} exists but does not verify; move it away and retry"]
    assert (target / name).read_bytes() == b"mine" and name not in requested


def test_fetch_failure_of_the_connection_is_reported(tmp_path, fake):
    def opener(url):
        raise OSError("no network")

    problems = fetch_cli.fetch(tmp_path / "f", opener=opener, say=lambda _: None)
    assert len(problems) == 4 and all("download failed: OSError" in p for p in problems)
    assert list((tmp_path / "f").iterdir()) == []


def test_fetch_refuses_plain_http():
    with pytest.raises(ValueError, match="only HTTPS"):
        fetch_cli._open_https("http://example.invalid/x")


def test_fetch_cli_exit_codes(tmp_path, fake, monkeypatch, capsys):
    opener, _ = serving(fake)
    monkeypatch.setattr(fetch_cli, "_open_https", opener)
    monkeypatch.setattr(fetch_cli.fetch, "__kwdefaults__", {"opener": opener, "say": print})
    assert fetch_cli.main(["--dir", str(tmp_path / "d"), "--quiet"]) == fetch_cli.EXIT_OK
    assert fetch_cli.main(["--bogus"]) == fetch_cli.EXIT_USAGE
