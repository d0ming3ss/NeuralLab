"""The `python -m nnlab.infer` entry point."""

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import nnlab.infer as cli
from nnlab.inference import load_model, read_trace, verify_trace

SRC = Path(__file__).resolve().parents[2] / "src"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main([str(a) for a in argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_writes_a_verifiable_trace_into_the_run(trained_run, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(trained_run, run)
    code, out, err = run_cli("--run", run, "--split", "val", "--index", "1")
    assert code == 0, err
    (bundle,) = (run / "traces").iterdir()
    trace = read_trace(bundle)
    model = load_model(run)
    assert trace.model_id == model.model_id
    assert trace.input["source"]["split"] == "val" and trace.input["source"]["index"] == 1
    assert verify_trace(trace, model).passed
    assert f"prediction {trace.predicted_class}" in out
    assert "numpy-reference" in out and "L1.linear" in out
    assert str(tmp_path) not in out + err


def test_out_quiet_and_latest(trained_run, tmp_path):
    code, out, err = run_cli("--run", trained_run, "--checkpoint", "latest", "--out",
                             tmp_path / "t", "--quiet", "--split", "test", "--index", "0")
    assert code == 0, err
    (bundle,) = (tmp_path / "t").iterdir()
    assert read_trace(bundle).model["provenance"]["checkpoint"] == "latest"
    assert out.strip() == "<path>"  # absolute paths are never printed
    assert not (trained_run / "traces").exists()


@pytest.mark.parametrize("argv, code", [
    ([], 2),
    (["--run"], 2),
    (["--run", "x", "--split", "holdout"], 2),
    (["--run", "x", "--index", "one"], 2),
    (["--run", "does-not-exist"], 2),
])
def test_usage_errors(argv, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run_cli(*argv)[0] == code


def test_bad_index_is_an_input_error(trained_run, tmp_path):
    code, _, err = run_cli("--run", trained_run, "--index", "100000", "--out", tmp_path)
    assert code == 3 and "input rejected" in err
    assert list(tmp_path.iterdir()) == []


def test_damaged_checkpoint_is_a_model_error(trained_run, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(trained_run, run)
    best = run / "checkpoints" / "best.npz"
    data = bytearray(best.read_bytes())
    data[len(data) // 2] ^= 0xFF
    best.write_bytes(bytes(data))
    code, _, err = run_cli("--run", run)
    assert code == 4 and "model rejected" in err


def test_help_and_import_have_no_side_effects(tmp_path):
    assert run_cli("--help")[0] == 0
    result = subprocess.run(
        [sys.executable, "-c", "import sys, nnlab.infer; print('numpy' in sys.modules)"],
        capture_output=True, text=True, check=True, timeout=60, cwd=tmp_path,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "False"
    assert os.listdir(tmp_path) == []
