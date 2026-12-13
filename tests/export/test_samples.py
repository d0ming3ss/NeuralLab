"""Validation samples stored next to an export for the app (Phase 3A)."""

import io
import json
import shutil

import numpy as np
import pytest

from nnlab.export import ExportError
from nnlab.export import samples as samples_module
from nnlab.export.manifest import canonical
from nnlab.export.samples import read_samples, write_samples


def write(tmp_path, n=5):
    raw = np.arange(n * 6, dtype=np.uint8).reshape(n, 2, 3)
    return write_samples(tmp_path, raw=raw, labels=np.arange(n) % 3, rows=np.arange(n) + 100,
                         dataset_fingerprint="sha256:" + "a" * 64, model_id="sha256:" + "b" * 64), raw


def test_round_trip_and_layout(tmp_path):
    description, raw = write(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["samples.json", "samples.u8"]
    loaded, inputs = read_samples(tmp_path)
    assert loaded == description and np.array_equal(inputs, raw)
    assert description["labels"] == [0, 1, 2, 0, 1] and description["source_rows"][0] == 100
    assert (tmp_path / "samples.json").read_bytes() == canonical(description)
    assert (tmp_path / "samples.u8").stat().st_mode & 0o777 == 0o644


def test_existing_samples_are_never_replaced(tmp_path):
    write(tmp_path)
    before = (tmp_path / "samples.u8").read_bytes()
    with pytest.raises(ExportError, match="already exists"):
        write(tmp_path, n=3)
    assert (tmp_path / "samples.u8").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["samples.json", "samples.u8"]


@pytest.mark.parametrize("damage", ["data", "json"])
def test_damaged_samples_are_rejected(tmp_path, damage):
    write(tmp_path)
    if damage == "data":
        data = bytearray((tmp_path / "samples.u8").read_bytes())
        data[0] ^= 1
        (tmp_path / "samples.u8").write_bytes(bytes(data))
    else:
        description = json.loads((tmp_path / "samples.json").read_text())
        (tmp_path / "samples.json").write_text(json.dumps(description, indent=1))
    with pytest.raises(ExportError):
        read_samples(tmp_path)


def test_mismatched_lengths_and_dtypes_are_refused(tmp_path):
    with pytest.raises(ExportError):
        write_samples(tmp_path, raw=np.zeros((2, 3), np.uint8), labels=np.zeros(3), rows=np.zeros(2),
                      dataset_fingerprint="x", model_id="y")
    with pytest.raises(ExportError):
        write_samples(tmp_path, raw=np.zeros((2, 3), np.int16), labels=np.zeros(2), rows=np.zeros(2),
                      dataset_fingerprint="x", model_id="y")
    assert list(tmp_path.iterdir()) == []


def test_cli_reports_a_missing_export(tmp_path):
    err = io.StringIO()
    assert samples_module.main([str(tmp_path / "none")], out=io.StringIO(), err=err) == 1
    assert "error" in err.getvalue()
