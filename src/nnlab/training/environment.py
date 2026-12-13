"""Technical description of the running environment, for run manifests.

Separate from `events` and `metrics` because it needs NumPy: those two stay
free of it, so an entry point can set BLAS thread variables first.

Everything is read from the running interpreter; no command is executed and
nothing is changed. Only version and platform strings are collected: no paths,
user name, host name or hardware identifiers.

What the values mean:
- python, numpy, os and machine are observed.
- blas and lapack are what NumPy's BUILD configuration records
  (`numpy.show_config`). That is not proof of the library loaded at run time,
  which is not inspected. "unavailable" and None mean NumPy did not report it.
- thread_variables are the values of the environment variables when this is
  called, not the number of threads a library actually uses.

None of this is part of the dataset fingerprint.
"""

import os
import platform
import re
from typing import Any, Final

import numpy as np

THREAD_VARIABLES: Final = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
# Library names and versions are short tokens. Anything else, such as a path, is not recorded.
_TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,63}")
# OMP_NUM_THREADS may be a comma-separated list, one value per nesting level.
_THREADS: Final = re.compile(r"\d{1,6}(,\d{1,6})*", re.ASCII)


def _token(value: Any) -> str | None:
    if not isinstance(value, str) or value == "unknown" or not _TOKEN.fullmatch(value):
        return None
    return value


def _build_dependencies() -> dict[str, Any]:
    try:
        return dict(np.show_config(mode="dicts")["Build Dependencies"])
    # A diagnostic must not stop a run, whatever this NumPy build does here.
    except Exception:
        return {}


def _library(dependencies: dict[str, Any], key: str) -> dict[str, Any]:
    entry = dependencies.get(key)
    entry = entry if isinstance(entry, dict) else {}
    name = _token(entry.get("name"))
    return {
        "status": "unavailable" if name is None else "build_configuration",
        "name": name,
        "version": _token(entry.get("version")),
    }


def _thread_value(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    return value if _THREADS.fullmatch(value) else "unrecognized"


def describe_environment() -> dict[str, Any]:
    """A new JSON-compatible dictionary with the same keys on every machine."""
    dependencies = _build_dependencies()
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "numpy": np.__version__,
        # An empty string from `platform` means unknown. `platform.processor()` and
        # `platform.platform()` are not used: they can run external commands.
        "os": {"system": platform.system() or None, "release": platform.release() or None},
        "machine": platform.machine() or None,
        "blas": _library(dependencies, "blas"),
        "lapack": _library(dependencies, "lapack"),
        "thread_variables": {name: _thread_value(name) for name in THREAD_VARIABLES},
    }
