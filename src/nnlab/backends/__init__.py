"""Backends: numerical implementations behind `nnlab.training.backend.Backend`.

Backend modules are imported only when a backend is created, so importing this
package loads no numerical implementation (and, later, no deep learning framework).
"""

from nnlab.training.backend import Backend
from nnlab.training.config import RunConfig
from nnlab.training.errors import ConfigError
from nnlab.training.seeding import RandomStreams


def create_backend(config: RunConfig) -> Backend:
    """The backend named by `config.backend`, initialized from the run's "init" stream."""
    if not isinstance(config, RunConfig):
        raise TypeError(f"config must be a RunConfig, got {type(config).__name__}")
    if config.backend == "numpy":
        from nnlab.backends.numpy_backend import NumpyBackend

        return NumpyBackend(
            layer_sizes=config.model.layer_sizes,
            dtype=config.model.dtype,
            optimizer=config.optimizer,
            rng=RandomStreams.from_config(config).init(),
        )
    raise ConfigError(f"unknown backend {config.backend!r}")
