"""Exceptions raised by the training infrastructure.

All derive from `TrainingError`, so callers can catch the whole family. Each
also derives from the closest built-in exception, so generic handlers still work.
"""


class TrainingError(Exception):
    """Base class for every error raised by `nnlab.training`."""


class ConfigError(TrainingError, ValueError):
    """A configuration is malformed, has unknown keys or contains invalid values."""


class ResumeMismatchError(TrainingError, ValueError):
    """A checkpoint does not belong to the configuration it is resumed with."""


class NonFiniteError(TrainingError, ArithmeticError):
    """A loss, logit, gradient, parameter or optimizer state value is NaN or infinite."""


class CheckpointError(TrainingError):
    """A checkpoint could not be written, or a stored checkpoint is invalid."""
