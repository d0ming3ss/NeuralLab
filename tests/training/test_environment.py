"""The environment description of run manifests."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nnlab.training import environment
from nnlab.training.environment import THREAD_VARIABLES, describe_environment


def strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def test_structure_and_observed_values():
    result = describe_environment()
    assert set(result) == {
        "python", "numpy", "os", "machine", "blas", "lapack", "thread_variables"
    }
    assert result["python"] == {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
    }
    assert result["numpy"] == np.__version__
    assert result["os"] == {"system": platform.system(), "release": platform.release()}
    assert result["machine"] == platform.machine()
    for library in ("blas", "lapack"):
        assert set(result[library]) == {"status", "name", "version"}
        assert result[library]["status"] in ("build_configuration", "unavailable")
        assert (result[library]["name"] is None) == (result[library]["status"] == "unavailable")
    assert set(result["thread_variables"]) == set(THREAD_VARIABLES)
    json.dumps(result, allow_nan=False)


def test_same_environment_gives_the_same_description():
    first = describe_environment()
    first["os"]["system"] = "changed"
    assert describe_environment() == describe_environment() != first


def test_no_paths_user_or_host_names():
    values = list(strings(describe_environment()))
    assert not any("/" in v or "\\" in v for v in values)
    private = {str(Path.home()), Path.home().name, platform.node(), sys.prefix}
    for secret in filter(lambda s: len(s) > 2, private):
        assert not any(secret.lower() in v.lower() for v in values)


def test_only_library_names_and_versions_are_taken_from_the_build_configuration(monkeypatch):
    config = {"Build Dependencies": {
        "blas": {"name": "openblas", "version": "0.3.1", "lib directory": "/Users/x/env/lib",
                 "include directory": "/Users/x/env/include"},
        "lapack": {"name": "/Users/x/lib/liblapack", "version": "unknown"},
    }}
    monkeypatch.setattr(environment.np, "show_config", lambda mode: config)
    result = describe_environment()
    assert result["blas"] == {
        "status": "build_configuration", "name": "openblas", "version": "0.3.1"
    }
    assert result["lapack"] == {"status": "unavailable", "name": None, "version": None}
    assert "/Users" not in json.dumps(result)


def _failing(mode):
    raise RuntimeError("no build information")


@pytest.mark.parametrize(
    "show_config",
    [_failing, lambda mode: None, lambda mode: {},
     lambda mode: {"Build Dependencies": {"blas": "?"}}],
    ids=["raises", "none", "empty", "malformed"],
)
def test_unavailable_library_information_is_explicit(monkeypatch, show_config):
    monkeypatch.setattr(environment.np, "show_config", show_config)
    result = describe_environment()
    unavailable = {"status": "unavailable", "name": None, "version": None}
    assert result["blas"] == result["lapack"] == unavailable


def test_thread_variables_are_reported_without_being_changed(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "/Users/x")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS", raising=False)
    before = dict(os.environ)
    assert describe_environment()["thread_variables"] == {
        "VECLIB_MAXIMUM_THREADS": None,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "unrecognized",
    }
    assert dict(os.environ) == before


def test_no_external_command_is_executed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("an external command was started")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for name in ("system", "popen", "posix_spawn", "posix_spawnp", "fork", "execv", "execve"):
        monkeypatch.setattr(os, name, forbidden, raising=False)
    # `platform` caches its results; clear them so they are really looked up again.
    monkeypatch.setattr(platform, "_uname_cache", None)
    monkeypatch.setattr(platform, "_platform_cache", {})
    describe_environment()
