"""Trace bundles: exact round trips, layout, and strict rejection of damaged bundles."""

import json
import os

import numpy as np
import pytest
from inference_helpers import make_input, make_model, run_trace

from nnlab.inference import BundleError, TraceError, array_input, neuron_contributions, read_trace, write_trace
from nnlab.inference.bundle import ALIGNMENT, TENSOR_FILE, TRACE_FILE, decode_trace, encode_trace
from test_inference_session import HidesHidden

from nnlab.inference import InferenceSession


def assert_same(a, b):
    assert a.trace_id == b.trace_id and a.created == b.created and a.mode == b.mode
    assert a.complete == b.complete
    assert a.model == b.model and a.backend == b.backend and a.input == b.input
    assert a.stages == b.stages and a.output == b.output and a.timing == b.timing
    assert a.expected_tensors == b.expected_tensors
    assert a.tensors.keys() == b.tensors.keys()
    for key, ra in a.tensors.items():
        rb = b.tensors[key]
        for field in ("role", "availability", "shape", "dtype", "reason", "parameter", "formula",
                      "sources", "summary"):
            assert getattr(ra, field) == getattr(rb, field), (key, field)
        if ra.data is None:
            assert rb.data is None
        else:
            assert ra.data.dtype == rb.data.dtype and ra.data.tobytes() == rb.data.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_round_trip_is_exact(tmp_path, dtype):
    trace, model, _ = run_trace(make_model(dtype=dtype), make_input(n=3, dtype=dtype))
    trace = trace.with_tensor(neuron_contributions(trace, model, 2, 1).record)
    path = write_trace(trace, tmp_path)
    assert path == tmp_path / trace.trace_id
    assert sorted(os.listdir(path)) == [TENSOR_FILE, TRACE_FILE]
    assert_same(trace, read_trace(path))


def test_round_trip_of_partial_and_unavailable_traces(tmp_path):
    model = make_model()
    run = InferenceSession(HidesHidden(model)).start(make_input())
    for _ in range(4):
        run.next()
    partial = run.trace()
    assert_same(partial, read_trace(write_trace(partial, tmp_path / "partial")))
    full = run.run_all()
    assert full.trace_id == partial.trace_id  # the same execution, so never two bundles in one place
    assert_same(full, read_trace(write_trace(full, tmp_path / "full")))


def test_uint8_and_int64_tensors_round_trip(tmp_path):
    from nnlab.inference import Flatten, ToFloat
    from nnlab.backends.numpy_reference import ReferenceEngine
    model = make_model(sizes=(6, 4, 3))
    session = InferenceSession(ReferenceEngine(model), preprocessing=[ToFloat(scale=1 / 255), Flatten()])
    trace = session.run(array_input(np.arange(6, dtype=np.uint8).reshape(1, 2, 3)))
    back = read_trace(write_trace(trace, tmp_path))
    assert back.values("input").dtype == np.uint8 and back.values("ranking").dtype == np.int64
    assert_same(trace, back)


def test_layout_is_aligned_little_endian_and_canonical(tmp_path):
    trace, _, _ = run_trace(sample=make_input(n=2))
    header, blob = encode_trace(trace)
    data = json.loads(header)
    assert header == json.dumps(data, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=True).encode()
    for key, entry in data["tensors"].items():
        if entry["storage"] is not None:
            offset, nbytes = entry["storage"]["offset"], entry["storage"]["nbytes"]
            assert offset % ALIGNMENT == 0
            stored = np.frombuffer(blob[offset:offset + nbytes], dtype=np.dtype(entry["dtype"]).newbyteorder("<"))
            assert stored.tobytes() == trace.values(key).astype(stored.dtype).tobytes()
        else:
            assert entry["sha256"] is None
    assert data["blob_bytes"] == len(blob)


def test_existing_bundles_are_never_overwritten_and_no_temporaries_remain(tmp_path):
    trace, _, _ = run_trace()
    write_trace(trace, tmp_path)
    with pytest.raises(BundleError, match="already exists"):
        write_trace(trace, tmp_path)
    assert os.listdir(tmp_path) == [trace.trace_id]


def test_private_paths_are_refused_on_write(tmp_path):
    from nnlab.backends.numpy_reference import ReferenceEngine
    sample = array_input(np.zeros((1, 6), np.float32))
    object.__setattr__(sample, "source", {"kind": "file", "name": "/Users/someone/digit.png"})
    trace = InferenceSession(ReferenceEngine(make_model())).run(sample)
    with pytest.raises(BundleError, match="path"):
        write_trace(trace, tmp_path)
    assert os.listdir(tmp_path) == []


# --- damaged bundles ---------------------------------------------------------------


def encoded():
    trace, _, _ = run_trace(sample=make_input(n=2))
    header, blob = encode_trace(trace)
    return json.loads(header), blob


def dump(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def damage_entry(data, key, **changes):
    data["tensors"][key].update(changes)
    return data


@pytest.mark.parametrize("damage", [
    lambda d, b: (dump({**d, "version": 2}), b),
    lambda d, b: (dump({**d, "format": "other"}), b),
    lambda d, b: (dump({**d, "extra": 1}), b),
    lambda d, b: (dump(d) + b" ", b),                                         # not canonical
    lambda d, b: (json.dumps(d, indent=1).encode(), b),
    lambda d, b: (dump(d), b + b"\0"),                                        # size mismatch
    lambda d, b: (dump(d), b[:-1]),
    lambda d, b: (dump(d), bytes([b[0] ^ 1]) + b[1:]),                        # flipped bit
    lambda d, b: (dump(damage_entry(d, "z1", sha256="0" * 64)), b),
    lambda d, b: (dump(damage_entry(d, "z1", storage={"offset": 4, "nbytes": 72})), b),  # unaligned
    lambda d, b: (dump(damage_entry(d, "z1", storage={"offset": 10**6, "nbytes": 72})), b),
    lambda d, b: (dump(damage_entry(d, "z1", shape=[3, 9])), b),              # size disagrees
    lambda d, b: (dump(damage_entry(d, "z1", dtype="float64")), b),
    lambda d, b: (dump(damage_entry(d, "z1", dtype="object")), b),
    lambda d, b: (dump(damage_entry(d, "z1", summary={"min": 0})), b),
    lambda d, b: (dump(damage_entry(d, "z1", availability="unavailable", reason="x")), b),
    lambda d, b: (dump(damage_entry(d, "W1", storage={"offset": 0, "nbytes": 4})), b),
    lambda d, b: (dump(damage_entry(d, "z1", storage=d["tensors"]["a1"]["storage"],
                                    sha256=d["tensors"]["a1"]["sha256"])), b),  # overlap
    lambda d, b: (dump({**d, "tensors": {k: v for k, v in d["tensors"].items() if k != "a2"}}), b),
    lambda d, b: (dump(d).replace(b'"complete":true', b'"complete":true,"complete":true'), b),
    lambda d, b: (dump(d).replace(b'"mode":"instant"', b'"mode":NaN'), b),
    lambda d, b: (b"\xff" + dump(d), b),
    lambda d, b: (dump({**d, "input": {**d["input"], "source": {"kind": "file",
                                                                 "name": "/Users/x/a.png"}}}), b),
], ids=range(23))
def test_damaged_bundles_are_rejected(damage):
    data, blob = encoded()
    header, blob = damage(data, blob)
    with pytest.raises(TraceError):
        decode_trace(header, blob)


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(BundleError, match="could not read"):
        read_trace(tmp_path)
