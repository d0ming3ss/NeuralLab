"""Import boundaries of the training infrastructure (Phase 1B).

- `nnlab.training` and `nnlab.data` must work with any backend, so they must not
  import `nnlab.numpy_nn`, `nnlab.backends` or a deep learning framework.
- `nnlab.data` imports only the standard library, NumPy and itself.
- `nnlab.training` imports only the standard library, NumPy, itself and `nnlab.data`.
- No module under `src/nnlab` imports PyTorch yet. When the PyTorch phase starts,
  this test is narrowed to exempt only the PyTorch backend and implementation.

The `numpy_nn` rules stay in `tests/test_independence.py`, which is unchanged.
Static checks resolve relative imports and `from package import module`; a
subprocess check also catches imports that only happen at run time.
"""

import ast
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
NNLAB = SRC / "nnlab"
FRAMEWORKS = {"torch", "torchvision", "torchaudio", "tensorflow", "keras", "jax"}
FORBIDDEN_FOR_SHARED = ("nnlab.numpy_nn", "nnlab.backends")
ALLOWED_INTERNAL = {
    "data": ("nnlab.data",),
    "training": ("nnlab.training", "nnlab.data"),
}


def module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imported_modules(path: Path) -> set[str]:
    """Absolute names of every module a file imports, including `from x import y` as x.y."""
    package = module_name(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".")
                base_parts = base_parts[: len(base_parts) - (node.level - 1)]
                base = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names.add(base)
            # `from nnlab import numpy_nn` imports a module even though node.module is "nnlab".
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def within(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def package_files(package: str) -> list[Path]:
    return sorted((NNLAB / package).rglob("*.py"))


def test_resolver_handles_relative_and_from_imports(tmp_path, monkeypatch):
    """The checks below are only as good as this resolver."""
    fake_src = tmp_path / "src"
    target = fake_src / "nnlab" / "training" / "sub" / "mod.py"
    target.parent.mkdir(parents=True)
    target.write_text(
        "from ...numpy_nn import model\n"
        "from .. import errors\n"
        "from nnlab import backends\n"
        "import torch.nn as nn\n"
    )
    monkeypatch.setattr(sys.modules[__name__], "SRC", fake_src)
    names = imported_modules(target)
    assert {"nnlab.numpy_nn.model", "nnlab.training.errors", "nnlab.backends", "torch.nn"} <= names


@pytest.mark.parametrize("package", ["data", "training"])
def test_shared_packages_respect_boundaries(package):
    files = package_files(package)
    if not files:
        if package == "training":
            pytest.fail("src/nnlab/training contains no modules; the path is wrong")
        pytest.skip(f"nnlab.{package} does not exist yet")
    stdlib = sys.stdlib_module_names
    for path in files:
        for module in imported_modules(path):
            top = module.split(".")[0]
            where = f"{path.relative_to(SRC)} imports {module}"
            assert top not in FRAMEWORKS, where
            assert not any(within(module, p) for p in FORBIDDEN_FOR_SHARED), where
            if top == "nnlab":
                assert any(within(module, p) for p in ALLOWED_INTERNAL[package]), where
            else:
                assert top in stdlib or top == "numpy", f"{where}, an unexpected dependency"


@pytest.mark.parametrize(
    "path", sorted(NNLAB.rglob("*.py")), ids=lambda p: str(p.relative_to(NNLAB))
)
def test_no_framework_imports_anywhere(path):
    for module in imported_modules(path):
        assert module.split(".")[0] not in FRAMEWORKS, f"{path.relative_to(SRC)} imports {module}"


INFERENCE_ALLOWED: Final = ("nnlab.inference", "nnlab.data", "nnlab.training.checkpoint",
                            "nnlab.training.config", "nnlab.training.seeding",
                            "nnlab.training.events", "nnlab.training.errors")


def test_inference_package_respects_boundaries():
    """Phase 2B: the trace contract is backend-independent and never reaches into training
    execution (trainer, run directories, the training entry point) or the math core."""
    files = package_files("inference")
    assert files, "src/nnlab/inference contains no modules; the path is wrong"
    stdlib = sys.stdlib_module_names
    for path in files:
        for module in imported_modules(path):
            top = module.split(".")[0]
            where = f"{path.relative_to(SRC)} imports {module}"
            assert top not in FRAMEWORKS, where
            if top == "nnlab":
                assert any(within(module, p) for p in INFERENCE_ALLOWED), where
            else:
                assert top in stdlib or top == "numpy", f"{where}, an unexpected dependency"


LEARNING_ALLOWED: Final = ("nnlab.learning", "nnlab.inference.verify", "nnlab.training.events")


def test_learning_package_respects_boundaries():
    """Phase 4A: the step-trace contract, bundles and float64 checks are backend-independent;
    recording (math core) lives in nnlab.backends.numpy_steptrace."""
    files = package_files("learning")
    assert files, "src/nnlab/learning contains no modules; the path is wrong"
    stdlib = sys.stdlib_module_names
    for path in files:
        for module in imported_modules(path):
            top = module.split(".")[0]
            where = f"{path.relative_to(SRC)} imports {module}"
            if top == "nnlab":
                assert any(within(module, p) for p in LEARNING_ALLOWED), where
            else:
                assert top in stdlib or top == "numpy", f"{where}, an unexpected dependency"


def test_importing_learning_loads_no_backend_and_no_numpy_nn_at_run_time():
    modules = [module_name(p) for p in package_files("learning")]
    code = (
        "import sys\n"
        f"for name in {modules!r}:\n"
        "    __import__(name)\n"
        "bad = sorted(m for m in sys.modules\n"
        "             if m.startswith(('nnlab.numpy_nn', 'nnlab.backends', 'nnlab.training.trainer',\n"
        "                              'nnlab.training.runs')))\n"
        "print(','.join(bad))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "", f"loaded at run time: {result.stdout.strip()}"


def test_only_backends_import_the_math_core():
    for path in sorted(NNLAB.rglob("*.py")):
        name = module_name(path)
        if within(name, "nnlab.numpy_nn") or within(name, "nnlab.backends"):
            continue
        for module in imported_modules(path):
            assert not within(module, "nnlab.numpy_nn"), f"{path.relative_to(SRC)} imports {module}"


def test_importing_inference_loads_no_backend_and_no_numpy_nn_at_run_time():
    modules = [module_name(p) for p in package_files("inference")]
    code = (
        "import sys\n"
        f"for name in {modules!r}:\n"
        "    __import__(name)\n"
        "bad = sorted(m for m in sys.modules\n"
        "             if m.startswith(('nnlab.numpy_nn', 'nnlab.backends', 'nnlab.training.trainer',\n"
        "                              'nnlab.training.runs')))\n"
        "print(','.join(bad))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "", f"loaded at run time: {result.stdout.strip()}"


def test_importing_training_modules_loads_no_backend_at_run_time():
    modules = [module_name(p) for p in package_files("training") + package_files("data")]
    code = (
        "import sys\n"
        f"for name in {modules!r}:\n"
        "    __import__(name)\n"
        "bad = sorted(m for m in sys.modules\n"
        "             if m.split('.')[0] in %r\n"
        "             or m.startswith(('nnlab.numpy_nn', 'nnlab.backends')))\n"
        "print(','.join(bad))\n" % (FRAMEWORKS,)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "", f"loaded at run time: {result.stdout.strip()}"


def test_importing_the_training_package_does_not_import_numpy():
    """An entry point must be able to set BLAS thread variables before NumPy loads."""
    result = subprocess.run(
        [sys.executable, "-c", "import sys, nnlab.training; print('numpy' in sys.modules)"],
        capture_output=True, text=True, check=True, timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "False"
