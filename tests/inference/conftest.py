import pytest
from inference_helpers import train_tiny_run


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """A small real training run shared by the tests of one module (do not modify it)."""
    return train_tiny_run(tmp_path_factory.mktemp("run"))
