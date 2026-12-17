"""Variable-depth logistic MLP. One weighted objective per full SCG step."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.special import expit

HIDDEN = (32, 16, 8, 4, 2)
# Finite-difference scale and initial damping, respectively.
SCG = {"archive": (5e-5, 5e-7), "legacy": (1e-5, 1e-6)}
BLOCK = 8192


def dimensions(d, depth):
    if not 1 <= depth <= 5:
        raise ValueError("Choose NN1 through NN5")
    return (d, *HIDDEN[:depth], 1)


def initialize(dims, seed):
    rng = np.random.default_rng(seed)
    pieces = []
    for a, b in zip(dims, dims[1:]):
        s = np.sqrt(6 / (a + b))
        pieces.extend((rng.uniform(-s, s, a * b), np.zeros(b)))
    return np.concatenate(pieces)


def layers(p, dims):
    j = 0
    for a, b in zip(dims, dims[1:]):
        k = j + a * b
        yield p[j:k].reshape(a, b), p[k : k + b]
        j = k + b
    if j != len(p):
        raise ValueError("Inconsistent parameter vector")


def forward(net, x):
    states = [x]
    for w, b in net[:-1]:
        states.append(expit(states[-1] @ w + b))
    w, b = net[-1]
    return (states[-1] @ w + b).ravel(), states


def blocks(n):
    for i in range(0, n, BLOCK):
        yield slice(i, min(i + BLOCK, n))


def objective(p, dims, x, y, weight):
    """The blocks limit peak RAM. They do not change the optimizer or weights."""
    net = list(layers(p, dims))
    grad = np.zeros_like(p)
    derivatives = list(layers(grad, dims))
    value = 0.0
    for s in blocks(len(y)):
        output, states = forward(net, x[s])
        error = output - y[s]
        weighted_error = weight[s] * error
        value += weighted_error @ error
        delta = 2 * weighted_error[:, None]
        for i in reversed(range(len(net))):
            dw, db = derivatives[i]
            dw += states[i].T @ delta
            db += delta.sum(axis=0)
            if i:
                delta = (delta @ net[i][0].T) * states[i] * (1 - states[i])
    return float(value), grad


def scg(fun, p, steps, profile, validation=None, trace=False):
    """Møller-style SCG with the numerical conventions stated in SOURCES.md."""
    sigma, damping = SCG[profile]
    loss, grad = fun(p)
    if not np.isfinite(loss) or not np.all(np.isfinite(grad)):
        raise ArithmeticError("Nonfinite initial loss or gradient")
    d = -grad
    refresh = True
    accepted = stale = best_epoch = attempted = 0
    best = p
    best_value = validation(p) if validation else None
    history = [float(loss)] if trace else None
    stop = "epochs"
    for epoch in range(1, steps + 1):
        if loss <= 0 or np.linalg.norm(grad) < 1e-6:
            stop = "goal" if loss <= 0 else "gradient"
            break
        attempted = epoch
        if refresh:
            slope = d @ grad
            if slope >= 0:
                d, slope = -grad, -(grad @ grad)
            norm2 = d @ d
            epsilon = sigma / np.sqrt(norm2)
            _, shifted = fun(p + epsilon * d)
            curvature = d @ (shifted - grad) / epsilon
        delta = curvature + damping * norm2
        if delta <= 0:
            delta = damping * norm2
            damping -= curvature / norm2
        step = -slope / delta
        trial = p + step * d
        trial_loss, trial_grad = fun(trial)
        ratio = 2 * (trial_loss - loss) / (step * slope)
        refresh = bool(np.isfinite(ratio) and ratio >= 0 and np.isfinite(trial_grad).all())
        if refresh:
            accepted += 1
            beta = (grad - trial_grad) @ trial_grad / slope
            d = -trial_grad if accepted % len(p) == 0 else -trial_grad + beta * d
            p, loss, grad = trial, trial_loss, trial_grad
            if trace:
                history.append(float(loss))
            if validation:
                val = validation(p)
                if val < best_value:
                    best_value, best, best_epoch, stale = val, p, epoch, 0
                else:
                    stale += 1
                if stale >= 6:
                    stop = "validation"
                    break
        if not refresh or ratio < 0.25:
            damping = min(4 * damping, 1e15)
        elif ratio > 0.75:
            damping = max(0.5 * damping, 1e-15)
    if accepted == 0 and attempted:
        raise ArithmeticError("SCG failed to accept any steps")
    return (best if validation else p), dict(
        attempts=attempted,
        accepted=accepted,
        stop=stop,
        last_scaled_loss=loss,
        best_validation_epoch=best_epoch if validation else None,
        best_validation_scaled_mse=best_value,
        accepted_loss_path=history,
    )


def scaling(x, method):
    if method == "zscore":
        offset, scale = x.mean(axis=0), x.std(axis=0)
    elif method == "minmax":
        low, high = x.min(axis=0), x.max(axis=0)
        offset, scale = (high + low) / 2, (high - low) / 2
    else:
        raise ValueError(method)
    return offset, np.where(scale > 1e-12, scale, 1.0)


@dataclass
class Network:
    dims: tuple
    params: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    location: float
    unit: float
    info: dict

    def __call__(self, x):
        net = list(layers(self.params, self.dims))
        out = np.empty(len(x))
        for s in blocks(len(x)):
            z = (x[s] - self.center) / self.scale
            out[s] = self.location + self.unit * forward(net, z)[0]
        if not np.isfinite(out).all():
            raise ArithmeticError("Network produced invalid values")
        return out


def fit(x, y, depth, cfg, seed, *, weight=None, validation=None):
    if x.ndim != 2 or y.shape != (len(x),) or not len(x):
        raise ValueError("Expected a nonempty design and a single target per row")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Check network data")
    if weight is None:
        weight = np.full(len(y), 1 / len(y))
    if weight.shape != y.shape or not (weight > 0).all() or not np.isclose(weight.sum(), 1):
        raise ValueError("Weights must be positive and sum to one")
    center, scale = scaling(x, cfg.scale)
    location, unit = scaling(y, cfg.scale)
    features, target = (x - center) / scale, (y - location) / unit
    dims = dimensions(x.shape[1], depth)
    val_loss = None
    if validation is not None:
        vx, vy = validation
        vx, vy = (vx - center) / scale, (vy - location) / unit

        def val_loss(p):
            pred, _ = forward(list(layers(p, dims)), vx)
            return float(np.mean((pred - vy) ** 2))

    def loss(p):
        return objective(p, dims, features, target, weight)

    params, info = scg(
        loss,
        initialize(dims, seed),
        cfg.steps,
        cfg.profile,
        val_loss,
        trace=getattr(cfg, "trace", False),
    )
    info.update(
        dimensions=dims,
        seed=int(seed),
        weights=len(params),
        parameter_sha256=sha256(params.astype("<f8", copy=False).tobytes()).hexdigest(),
    )
    return Network(dims, params, center, scale, float(location), float(unit), info)
