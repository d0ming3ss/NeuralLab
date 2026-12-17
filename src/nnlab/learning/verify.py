"""Independent verification of a training-step trace, in float64 (Phase 4A).

`verify_step_trace` uses only the trace itself: every stage is recomputed in
float64 from the trace's own inputs to that stage and compared with a rounding
bound, so a fault is attributed to the stage where it happens. Nothing computed
here is put into a trace. The NNLabCore port (4B) implements the same checks.

u is the unit roundoff of the model dtype, γ_k = k·u / (1 − k·u), N the batch
size, n a fan-in or fan-out, "tiny" = 1e-30 absorbs underflow.

    L{l}.linear   |Z_l − (A_(l−1)·W_l + b_l)| ≤ γ_(n+2)·(|A|·|W| + |b|)
    L{l}.relu     A_l == max(Z_l, 0) exactly
    loss          per sample: |ℓ_i − ℓ64_i| ≤ 4u·(max_j|z_ij − m_i| + lse_i + C + 4),
                  ℓ64_i = lse_i − (z_iy − m_i), m_i = max_j z_ij, lse_i = log Σ_j e^(z_ij − m_i);
                  the batch loss within the mean of those bounds + N·u·|loss|
    dlogits       |dlogits − (softmax64(Z_L) − onehot(y)) / N| ≤ 40·u / N
    D{l}          |D_l − (D_(l+1)·W_(l+1)ᵀ) ⊙ [Z_l > 0]| ≤ γ_(n+2)·(|D_(l+1)|·|W_(l+1)|ᵀ),
                  and exactly 0 where Z_l ≤ 0 (D_L is dlogits)
    dW{l}, db{l}  |dW_l − A_(l−1)ᵀ·D_l| ≤ γ_(N+2)·(|A|ᵀ·|D|), |db_l − Σ_i D_l| ≤ γ_(N+2)·Σ_i|D_l|
    gradcheck     central differences of the float64 loss (h = 1e-5) on 16 entries per
                  parameter (8 largest gradients, 8 spread evenly): error
                  |g − n| / max(|g|, |n|, 1e-4·max(1, |L|)) ≤ GRADCHECK_TOLERANCE;
                  entries whose perturbation flips a ReLU are skipped and counted
    adam.{p}      m' vs β1·m + (1−β1)·g within 4u·(β1|m| + (1−β1)|g|),
                  v' vs β2·v + (1−β2)·g² within 6u·(β2·v + (1−β2)·g²),
                  p' vs p − lr·(m'/(1−β1^t)) / (√(v'/(1−β2^t)) + ε) within
                  16u·|update| + 2u·|p'|   (m, v = 0 on Adam's first step)
    sgd.{p}       p' vs p − lr·g within 3u·|lr·g| + 2u·|p'|
    delta.{p}     <p>.delta == <p>.after − <p>.before exactly (one IEEE subtraction)
    chain         step k's state before == step (k−1)'s state after, bit for bit
    loss_after    |loss_after − loss64(after)| ≤ LOSS_AFTER_TOLERANCE·max(1, |loss|): a
                  measured tolerance for a float32 forward through all layers, not a
                  rounding bound
"""

from typing import Final

import numpy as np

from nnlab.inference.verify import Check, Verification
from nnlab.learning.trace import StepTrace, parameter_names

TINY: Final = 1e-30
GRADCHECK_STEP: Final = 1e-5
GRADCHECK_FLOOR: Final = 1e-4
GRADCHECK_TOLERANCE: Final = 1e-3
GRADCHECK_ENTRIES: Final = 16
LOSS_AFTER_TOLERANCE: Final = 1e-5


def _gamma(k: int, u: float) -> float:
    return k * u / (1 - k * u)


def _f64(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float64)


def _bounded(name: str, value: np.ndarray, exact: np.ndarray, bound: np.ndarray,
             note: str = "") -> Check:
    if value.shape != exact.shape:
        return Check(name, False, note=f"shape {value.shape}, expected {exact.shape}")
    error = np.abs(_f64(value) - exact)
    bound = np.broadcast_to(bound, error.shape)
    if not (np.isfinite(error).all() and np.isfinite(bound).all()):
        return Check(name, False, note="non-finite expected value or bound")
    ok = bool((error <= bound).all())
    return Check(name, ok, float(error.max(initial=0.0)), float(bound.max(initial=0.0)), note)


def _log_softmax64(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(log p, shifted z − m, lse) in float64."""
    shifted = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return shifted - lse, shifted, lse


def _loss64(z: np.ndarray, y: np.ndarray) -> float:
    log_p, _, _ = _log_softmax64(z)
    return float(-log_p[np.arange(y.size), y].mean())


def _forward_from(layer: int, z: np.ndarray, params64: dict, num_layers: int):
    """Logits and ReLU patterns from the pre-activation of `layer` on, in float64."""
    patterns = []
    for next_layer in range(layer + 1, num_layers + 1):
        patterns.append(z > 0)
        z = np.maximum(z, 0) @ params64[f"W{next_layer}"] + params64[f"b{next_layer}"]
    return z, patterns


def spread_entries(size: int, count: int) -> np.ndarray:
    """`count` entries spread evenly over a flattened tensor: floor((k + 1/2)·size/count).

    Deterministic and portable (no random generator), so the Swift port samples the
    same entries.
    """
    count = min(count, size)
    return np.array([(2 * k + 1) * size // (2 * count) for k in range(count)], dtype=np.int64)


def gradient_check(step, num_layers: int) -> list[Check]:
    """Central differences of the float64 loss for sampled parameter entries.

    Perturbing W_l[i, j] by h changes only column j of Z_l by h·A_(l−1)[:, i]
    (b_l[j]: by h), so the forward pass restarts at layer l.
    """
    params64 = {name: _f64(step.array(f"{name}.before")) for name in parameter_names(num_layers)}
    y = step.array("y")
    inputs = [_f64(step.array("A0"))]
    pre = []
    for layer in range(1, num_layers + 1):
        pre.append(inputs[-1] @ params64[f"W{layer}"] + params64[f"b{layer}"])
        if layer < num_layers:
            inputs.append(np.maximum(pre[-1], 0))
    base_loss = _loss64(pre[-1], y)
    floor = GRADCHECK_FLOOR * max(1.0, abs(base_loss))
    checks = []
    for name in parameter_names(num_layers):
        layer = int(name[1:])
        grad = step.array(f"d{name}")
        half = GRADCHECK_ENTRIES // 2
        flat = np.unique(np.concatenate([
            np.argsort(np.abs(grad), axis=None, kind="stable")[-half:],
            spread_entries(grad.size, half),
        ]))
        z_base = pre[layer - 1]
        _, base_patterns = _forward_from(layer, z_base, params64, num_layers)
        worst, skipped, used = 0.0, 0, 0
        for f in flat:
            index = np.unravel_index(int(f), grad.shape)
            column = index[-1]
            change = inputs[layer - 1][:, index[0]] if name[0] == "W" else 1.0
            values = []
            crossed = False
            for sign in (1.0, -1.0):
                z = z_base.copy()
                z[:, column] += sign * GRADCHECK_STEP * change
                logits, patterns = _forward_from(layer, z, params64, num_layers)
                if not all(np.array_equal(a, b) for a, b in zip(base_patterns, patterns)):
                    crossed = True
                    break
                values.append(_loss64(logits, y))
            if crossed:
                skipped += 1
                continue
            numeric = (values[0] - values[1]) / (2 * GRADCHECK_STEP)
            analytic = float(grad[index])
            scale = max(abs(analytic), abs(numeric), floor)
            worst = max(worst, abs(analytic - numeric) / scale)
            used += 1
        note = f"{used} entries" + (f", {skipped} skipped (ReLU kink)" if skipped else "")
        if used == 0:
            checks.append(Check(f"gradcheck.{name}", None, note=note))
        else:
            checks.append(Check(f"gradcheck.{name}", worst <= GRADCHECK_TOLERANCE, worst,
                                GRADCHECK_TOLERANCE, note))
    return checks


def _optimizer_checks(trace: StepTrace, step, u: float) -> list[Check]:
    settings = trace.optimizer
    lr = float(settings["learning_rate"])
    checks = []
    for name in parameter_names(trace.num_layers):
        g = _f64(step.array(f"d{name}"))
        p = _f64(step.array(f"{name}.before"))
        p_after = step.array(f"{name}.after")
        if settings["name"] == "sgd":
            update = lr * g
            checks.append(_bounded(f"sgd.{name}", p_after, p - update,
                                   3 * u * np.abs(update) + 2 * u * np.abs(_f64(p_after)) + TINY))
            continue
        b1, b2, eps = (float(settings[k]) for k in ("beta1", "beta2", "eps"))
        t_before, t = step.optimizer_t
        if t_before:
            m, v = _f64(step.array(f"m.{name}.before")), _f64(step.array(f"v.{name}.before"))
        else:
            m, v = np.zeros_like(p), np.zeros_like(p)
        m_after, v_after = step.array(f"m.{name}.after"), step.array(f"v.{name}.after")
        m_ok = _bounded(f"adam.m.{name}", m_after, b1 * m + (1 - b1) * g,
                        4 * u * (b1 * np.abs(m) + (1 - b1) * np.abs(g)) + TINY)
        v_ok = _bounded(f"adam.v.{name}", v_after, b2 * v + (1 - b2) * g * g,
                        6 * u * (b2 * v + (1 - b2) * g * g) + TINY)
        with np.errstate(invalid="ignore"):  # a negative v' gives NaN: the check fails
            update = lr * (_f64(m_after) / (1 - b1 ** t)) / (np.sqrt(_f64(v_after) / (1 - b2 ** t)) + eps)
        p_ok = _bounded(f"adam.{name}", p_after, p - update,
                        16 * u * np.abs(update) + 2 * u * np.abs(_f64(p_after)) + TINY)
        checks.extend([m_ok, v_ok, p_ok])
    return checks


def _state_names(trace: StepTrace, step) -> list[str]:
    names = list(parameter_names(trace.num_layers))
    if trace.optimizer["name"] == "adam":
        names += [f"{m}.{n}" for m in ("m", "v") for n in parameter_names(trace.num_layers)]
    return names


def verify_step(trace: StepTrace, step, *, gradcheck: bool = True) -> list[Check]:
    """Every check of one step, named "step k.<check>"."""
    u = float(np.finfo(np.dtype(trace.model["dtype"])).eps) / 2
    num_layers = trace.num_layers
    at = f"step {step.index}"
    checks: list[Check] = []
    n_batch = step.size

    for layer in range(1, num_layers + 1):
        a = _f64(step.array(f"A{layer - 1}"))
        w, b = _f64(step.array(f"W{layer}.before")), _f64(step.array(f"b{layer}.before"))
        bound = _gamma(w.shape[0] + 2, u) * (np.abs(a) @ np.abs(w) + np.abs(b)) + TINY
        checks.append(_bounded(f"L{layer}.linear", step.array(f"Z{layer}"), a @ w + b, bound))
        if layer < num_layers:
            z, out = step.array(f"Z{layer}"), step.array(f"A{layer}")
            checks.append(Check(f"L{layer}.relu", bool(np.array_equal(out, np.maximum(z, 0)))))

    y = step.array("y")
    z = _f64(step.array(f"Z{num_layers}"))
    rows = np.arange(n_batch)
    log_p, shifted, lse = _log_softmax64(z)
    per_sample64 = -log_p[rows, y]
    classes = z.shape[1]
    sample_bound = 4 * u * (np.abs(shifted).max(axis=1) + lse[:, 0] + classes + 4)
    per_sample = _bounded("loss.per_sample", step.array("loss_per_sample"), per_sample64,
                          sample_bound + TINY)
    loss64 = float(per_sample64.mean())
    loss_bound = float(sample_bound.mean()) + n_batch * u * abs(loss64) + TINY
    loss_error = abs(step.loss - loss64)
    checks.append(Check("loss", loss_error <= loss_bound, loss_error, loss_bound))
    checks.append(per_sample)

    onehot = np.zeros_like(z)
    onehot[rows, y] = 1.0
    expected = (np.exp(log_p) - onehot) / n_batch
    checks.append(_bounded("dlogits", step.array("dlogits"), expected, 40 * u / n_batch + TINY))

    errors = {num_layers: step.array("dlogits")}
    for layer in range(1, num_layers):
        errors[layer] = step.array(f"D{layer}")
    for layer in range(num_layers - 1, 0, -1):
        upper = _f64(errors[layer + 1])
        w = _f64(step.array(f"W{layer + 1}.before"))
        mask = step.array(f"Z{layer}") > 0
        exact = (upper @ w.T) * mask
        bound = _gamma(w.shape[1] + 2, u) * (np.abs(upper) @ np.abs(w).T) + TINY
        check = _bounded(f"D{layer}", errors[layer], exact, bound)
        if check.passed and not (errors[layer][~mask] == 0).all():
            check = Check(check.stage, False, check.max_error, check.bound,
                          "non-zero where ReLU was inactive")
        checks.append(check)

    for layer in range(1, num_layers + 1):
        a, d = _f64(step.array(f"A{layer - 1}")), _f64(errors[layer])
        gamma = _gamma(n_batch + 2, u)
        checks.append(_bounded(f"dW{layer}", step.array(f"dW{layer}"), a.T @ d,
                               gamma * (np.abs(a).T @ np.abs(d)) + TINY))
        checks.append(_bounded(f"db{layer}", step.array(f"db{layer}"), d.sum(axis=0),
                               gamma * np.abs(d).sum(axis=0) + TINY))

    if gradcheck:
        checks.extend(gradient_check(step, num_layers))
    checks.extend(_optimizer_checks(trace, step, u))

    for name in parameter_names(num_layers):
        delta = step.array(f"{name}.after") - step.array(f"{name}.before")
        checks.append(Check(f"delta.{name}", bool(np.array_equal(step.array(f"{name}.delta"), delta))))

    params_after = {name: _f64(step.array(f"{name}.after")) for name in parameter_names(num_layers)}
    a = _f64(step.array("A0"))
    for layer in range(1, num_layers + 1):
        z_after = a @ params_after[f"W{layer}"] + params_after[f"b{layer}"]
        a = np.maximum(z_after, 0)
    after64 = _loss64(z_after, y)
    tolerance = LOSS_AFTER_TOLERANCE * max(1.0, abs(after64))
    error = abs(step.loss_after - after64)
    checks.append(Check("loss_after", error <= tolerance, error, tolerance,
                        "measured tolerance, not a rounding bound"))
    return [Check(f"{at}.{c.stage}", c.passed, c.max_error, c.bound, c.note) for c in checks]


def verify_step_trace(trace: StepTrace, *, gradcheck: bool = True) -> Verification:
    if not isinstance(trace, StepTrace):
        raise TypeError(f"expected a StepTrace, got {type(trace).__name__}")
    checks: list[Check] = []
    for position, step in enumerate(trace.steps):
        checks.extend(verify_step(trace, step, gradcheck=gradcheck))
        if position:
            previous = trace.steps[position - 1]
            same = all(np.array_equal(step.array(f"{name}.before"), previous.array(f"{name}.after"))
                       for name in _state_names(trace, step))
            checks.append(Check(f"step {step.index}.chain", same,
                                note="state before equals the previous step's state after"))
    return Verification(tuple(checks))
