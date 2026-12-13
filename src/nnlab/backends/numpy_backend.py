"""NumPy backend: the Phase 1A `MLP` and optimizers behind the `Backend` contract.

This is the only module that imports `nnlab.numpy_nn`.

Training step, in order; each check raises before anything after it runs:
  1. batch checks                                   BatchError
  2. forward pass, logits finite                    NonFiniteError
  3. mean cross-entropy finite                      NonFiniteError
  4. backward pass, every gradient finite           NonFiniteError
  5. optimizer step
  6. every parameter and every optimizer state
     array (Adam m and v) finite                    NonFiniteError
Failures in steps 1-4 change nothing but the model's activation cache and
`MLP.grads`: parameters and optimizer state are untouched, because the
optimizer never runs. If step 6 fails, or step 5 does not complete (for example
on KeyboardInterrupt), the parameters and optimizer state cannot be trusted.
Nothing is rolled back: the backend records the failure and refuses
`train_step`, `eval_mode` and `state_dict` until a valid state is loaded.

Floating-point warnings are silenced inside training and evaluation. The
explicit checks report every NaN or infinity instead, as a NonFiniteError.

Evaluation uses `MLP.logits` (D1), which leaves the backward cache alone, and
never touches the optimizer or a random generator. While `eval_mode()` is
active, the parameters and the optimizer state arrays are read-only (D13), so
an accidental in-place write raises instead of changing the model. Each
array's own writeable flag is restored on exit, also after an exception.
"""

import contextlib
import math
import platform
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Final

import numpy as np

from nnlab.numpy_nn import losses
from nnlab.numpy_nn.model import MLP
from nnlab.numpy_nn.optimizers import SGD, Adam
from nnlab.training.backend import (
    BackendState,
    BackendStateError,
    BackendUsageError,
    BatchError,
    EvalResult,
    StepResult,
)
from nnlab.training.config import OptimizerConfig
from nnlab.training.errors import NonFiniteError

STATE_FORMAT: Final = 1
# Optimizer attributes that hold one state array per parameter. They are saved,
# loaded, checked after every step and made read-only during evaluation.
OPTIMIZER_STATE_ARRAYS: Final = {"sgd": (), "adam": ("m", "v")}


def _require_finite(kind: str, arrays: Mapping[str, np.ndarray]) -> None:
    bad = [name for name, array in arrays.items() if not np.isfinite(array).all()]
    if bad:
        raise NonFiniteError(f"non-finite {kind}: {', '.join(bad)}")


def _thaw(value: Any) -> Any:
    """Plain dicts and lists from frozen state metadata, for comparison."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


class NumpyBackend:
    """Trains a NumPy `MLP` with SGD or Adam. Model and optimizer are private.

    The backend builds its own model and optimizer, so no caller holds a
    reference to its arrays; `state_dict` returns copies and `load_state_dict`
    copies in.
    """

    name = "numpy"

    def __init__(
        self,
        *,
        layer_sizes: Sequence[int],
        dtype: str,
        optimizer: OptimizerConfig,
        rng: np.random.Generator,
    ) -> None:
        """`rng` initializes the parameters (the "init" random stream) and is not kept."""
        if not isinstance(optimizer, OptimizerConfig):
            raise TypeError(f"optimizer must be an OptimizerConfig, got {type(optimizer).__name__}")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
        self._model = MLP(layer_sizes, rng=rng, dtype=dtype)
        if optimizer.name == "sgd":
            self._optimizer: SGD | Adam = SGD(optimizer.learning_rate)
        else:
            self._optimizer = Adam(
                optimizer.learning_rate, optimizer.beta1, optimizer.beta2, optimizer.eps
            )
        self._optimizer_name = optimizer.name
        self._in_eval = False
        self._failure: str | None = None

    # --- description ------------------------------------------------------

    @property
    def learning_rate(self) -> float:
        return float(self._optimizer.learning_rate)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layer_sizes": list(self._model.layer_sizes),
            "dtype": self._model.dtype.name,
            "num_parameters": sum(int(p.size) for p in self._model.params.values()),
            "optimizer": self._optimizer_settings(),
            "versions": {"numpy": np.__version__, "python": platform.python_version()},
        }

    def _optimizer_settings(self) -> dict[str, Any]:
        settings: dict[str, Any] = {
            "name": self._optimizer_name,
            "learning_rate": float(self._optimizer.learning_rate),
        }
        if isinstance(self._optimizer, Adam):
            for key in ("beta1", "beta2", "eps"):
                settings[key] = float(getattr(self._optimizer, key))
        return settings

    # --- checks -----------------------------------------------------------

    def _require_usable(self, operation: str) -> None:
        if self._failure is not None:
            raise BackendUsageError(
                f"{operation} refused: {self._failure}. Load a valid state first."
            )

    def _check_batch(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate a batch and return x in the model dtype (not copied if it already is)."""
        num_features = self._model.layer_sizes[0]
        num_classes = self._model.layer_sizes[-1]
        if not isinstance(x, np.ndarray):
            raise BatchError(f"x must be a numpy array, got {type(x).__name__}")
        if not np.issubdtype(x.dtype, np.floating):
            raise BatchError(f"x must be floating point, got dtype {x.dtype}")
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != num_features:
            raise BatchError(f"x must have shape (N, {num_features}) with N >= 1, got {x.shape}")
        if not isinstance(y, np.ndarray):
            raise BatchError(f"y must be a numpy array, got {type(y).__name__}")
        # bool is not an integer dtype in NumPy, so it is rejected here too.
        if not np.issubdtype(y.dtype, np.integer):
            raise BatchError(f"y must hold integer labels, got dtype {y.dtype}")
        if y.shape != (x.shape[0],):
            raise BatchError(f"y must have shape ({x.shape[0]},), got {y.shape}")
        if y.min() < 0 or y.max() >= num_classes:
            raise BatchError(f"labels must lie in [0, {num_classes - 1}]")
        if not np.isfinite(x).all():
            raise BatchError("x contains NaN or infinity")
        with np.errstate(over="ignore"):
            x = x.astype(self._model.dtype, copy=False)
        if not np.isfinite(x).all():
            raise BatchError(f"x overflows the model dtype {self._model.dtype}")
        return x, y

    def _optimizer_arrays(self) -> dict[str, np.ndarray]:
        """Every optimizer state array, named "optimizer.<state>.<param>"."""
        return {
            f"optimizer.{attr}.{param}": array
            for attr in OPTIMIZER_STATE_ARRAYS[self._optimizer_name]
            for param, array in getattr(self._optimizer, attr).items()
        }

    def _check_after_update(self) -> None:
        _require_finite(
            "parameter", {f"model.{k}": v for k, v in self._model.params.items()}
        )
        _require_finite("optimizer state", self._optimizer_arrays())
        if isinstance(self._optimizer, Adam):
            t = self._optimizer.t
            if isinstance(t, bool) or not isinstance(t, int) or t < 1:
                raise BackendStateError(f"Adam timestep must be a positive integer, got {t!r}")

    # --- training ---------------------------------------------------------

    def train_step(self, x: np.ndarray, y: np.ndarray) -> StepResult:
        if self._in_eval:
            raise BackendUsageError("train_step is not allowed inside eval_mode()")
        self._require_usable("train_step")
        x, y = self._check_batch(x, y)
        model = self._model
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logits = model.forward(x)
            _require_finite("training logits", {"logits": logits})
            loss = losses.cross_entropy(logits, y)
            if not math.isfinite(loss):
                raise NonFiniteError(f"non-finite training loss: {loss}")
            grads = model.backward(losses.cross_entropy_grad(logits, y))
            # Up to here, parameters and optimizer state are untouched.
            _require_finite("gradient", grads)
            correct = int(np.count_nonzero(np.argmax(logits, axis=1) == y))

            # Marked failed until the update is verified, so an exception or an
            # interrupt inside the step also leaves the backend refusing to continue.
            self._failure = "the last optimizer step did not complete"
            self._optimizer.step(model.params, grads)
            try:
                self._check_after_update()
            except (NonFiniteError, BackendStateError) as error:
                self._failure = f"the last optimizer step produced invalid state ({error})"
                raise
            self._failure = None
        return StepResult(loss=loss, correct=correct, size=int(y.size))

    # --- evaluation -------------------------------------------------------

    @contextlib.contextmanager
    def eval_mode(self) -> Iterator[None]:
        if self._in_eval:
            raise BackendUsageError("eval_mode() is already active; it is not reentrant")
        self._require_usable("eval_mode")
        arrays = [*self._model.params.values(), *self._optimizer_arrays().values()]
        # A read-only flag on a view would not stop writes through its base.
        for array in arrays:
            if not array.flags.owndata:
                raise RuntimeError("backend arrays must own their memory to be protected")
        writeable = [array.flags.writeable for array in arrays]
        self._in_eval = True
        try:
            for array in arrays:
                array.flags.writeable = False
            yield
        finally:
            for array, flag in zip(arrays, writeable):
                array.flags.writeable = flag
            self._in_eval = False

    def eval_batch(self, x: np.ndarray, y: np.ndarray) -> EvalResult:
        if not self._in_eval:
            raise BackendUsageError("eval_batch is only allowed inside eval_mode()")
        x, y = self._check_batch(x, y)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logits = self._model.logits(x)
            _require_finite("evaluation logits", {"logits": logits})
            loss_sum = losses.cross_entropy(logits, y) * y.size
            if not math.isfinite(loss_sum):
                raise NonFiniteError(f"non-finite evaluation loss: {loss_sum}")
            correct = int(np.count_nonzero(np.argmax(logits, axis=1) == y))
        return EvalResult(loss_sum=loss_sum, correct=correct, size=int(y.size))

    # --- state ------------------------------------------------------------

    def _meta(self) -> dict[str, Any]:
        optimizer = self._optimizer_settings()
        if isinstance(self._optimizer, Adam):
            optimizer["t"] = self._optimizer.t
        return {
            "backend": self.name,
            "format": STATE_FORMAT,
            "layer_sizes": list(self._model.layer_sizes),
            "dtype": self._model.dtype.name,
            "optimizer": optimizer,
        }

    def state_dict(self) -> BackendState:
        self._require_usable("state_dict")
        arrays = {f"model.{k}": v for k, v in self._model.params.items()}
        arrays.update(self._optimizer_arrays())
        return BackendState(arrays=arrays, meta=self._meta())  # BackendState copies

    def _check_meta(self, meta: Any) -> int | None:
        """Return Adam's timestep (None for SGD) if `meta` fits this backend."""
        data = _thaw(meta)
        if not isinstance(data, dict) or not isinstance(data.get("optimizer"), dict):
            raise BackendStateError("state meta must contain an 'optimizer' object")
        t = None
        if isinstance(self._optimizer, Adam):
            if "t" not in data["optimizer"]:
                raise BackendStateError("state meta is missing the Adam timestep optimizer.t")
            t = data["optimizer"].pop("t")
            if isinstance(t, bool) or not isinstance(t, int) or t < 0:
                raise BackendStateError(f"Adam timestep must be an integer >= 0, got {t!r}")
        expected = self._meta()
        expected["optimizer"].pop("t", None)
        if data != expected:
            raise BackendStateError(
                f"state does not fit this backend: expected meta {expected} "
                f"(plus the Adam timestep), got {_thaw(meta)}"
            )
        return t

    def load_state_dict(self, state: BackendState) -> None:
        if self._in_eval:
            raise BackendUsageError("load_state_dict is not allowed inside eval_mode()")
        if not isinstance(state, BackendState):
            raise BackendStateError(f"state must be a BackendState, got {type(state).__name__}")
        t = self._check_meta(state.meta)

        # Adam keeps no moment arrays before its first step.
        attrs = OPTIMIZER_STATE_ARRAYS[self._optimizer_name] if t else ()
        expected = {f"model.{k}": v for k, v in self._model.params.items()}
        for attr in attrs:
            expected.update({f"optimizer.{attr}.{k}": v for k, v in self._model.params.items()})
        missing = sorted(set(expected) - set(state.arrays))
        unknown = sorted(set(state.arrays) - set(expected))
        if missing or unknown:
            raise BackendStateError(
                f"state arrays do not fit this backend: missing {missing}, unknown {unknown}"
            )
        for name, reference in expected.items():
            array = state.arrays[name]
            if array.dtype != reference.dtype or array.shape != reference.shape:
                raise BackendStateError(
                    f"{name} must be {reference.dtype} with shape {reference.shape}, "
                    f"got {array.dtype} with shape {array.shape}"
                )
        _require_finite("values in the state", state.arrays)
        for name, array in state.arrays.items():
            if name.startswith("optimizer.v.") and (array < 0).any():
                raise BackendStateError(f"{name} holds negative second moments")

        # Everything is valid: build private, writeable, owned copies, then commit.
        def owned(name: str) -> np.ndarray:
            return np.array(state.arrays[name], copy=True, order="C")

        params = {k: owned(f"model.{k}") for k in self._model.params}
        moments = {
            attr: {k: owned(f"optimizer.{attr}.{k}") for k in self._model.params}
            for attr in attrs
        }
        self._model.params.update(params)
        if isinstance(self._optimizer, Adam):
            self._optimizer.t = t
            self._optimizer.m = moments.get("m", {})
            self._optimizer.v = moments.get("v", {})
        self._failure = None
