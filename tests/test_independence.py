"""The NumPy implementation must not depend on any deep learning framework."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "nnlab" / "numpy_nn"
FORBIDDEN = {"torch", "torchvision", "tensorflow", "keras", "jax"}


def imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("path", sorted(PACKAGE.rglob("*.py")), ids=lambda p: p.name)
def test_only_numpy_stdlib_and_itself(path):
    for module in imported_modules(path):
        top = module.split(".")[0]
        assert top not in FORBIDDEN, f"{path.name} imports {module}"
        assert top in {"numpy", "collections"} or module.startswith("nnlab.numpy_nn"), (
            f"{path.name} has an unexpected dependency: {module}"
        )
