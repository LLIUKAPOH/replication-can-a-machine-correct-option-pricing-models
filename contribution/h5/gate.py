"""Constant and neural mixing coefficients estimated on the early period only."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .local import FEATURES

WIDTH = 8
L2 = 1e-4
SEED = 42
MAXITER = 300


def constant_weight(nn, local, y):
    """Constrained least squares on the line segment between the experts."""
    delta = nn - local
    denom = float(delta @ delta)
    if denom == 0:
        return 0.5
    return float(np.clip(delta @ (y - local) / denom, 0.0, 1.0))


def unpack(theta, dim):
    n = dim * WIDTH
    w = theta[:n].reshape(dim, WIDTH)
    b, v, c = theta[n : n + WIDTH], theta[n + WIDTH : -1], theta[-1]
    return w, b, v, c


def initialize(dim, fixed):
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, np.sqrt(2 / (dim + WIDTH)), (dim, WIDTH))
    v = rng.normal(0, 0.1, WIDTH)
    c = logit(np.clip(fixed, 0.01, 0.99))
    return np.r_[w.ravel(), np.zeros(WIDTH), v, c]


def loss_grad(theta, x, delta, residual, sse0):
    """SSE of the mixture / local SSE plus ridge on both weight matrices."""
    w, b, v, c = unpack(theta, x.shape[1])
    h = np.tanh(x @ w + b)
    g = expit(h @ v + c)
    error = residual + g * delta
    loss = error @ error / sse0 + L2 * (np.sum(w * w) + v @ v)
    dz = (2 / sse0) * error * delta * g * (1 - g)
    dv = h.T @ dz + 2 * L2 * v
    dh = dz[:, None] * v * (1 - h * h)
    dw = x.T @ dh + 2 * L2 * w
    return float(loss), np.r_[dw.ravel(), dh.sum(axis=0), dv, dz.sum()]


@dataclass(frozen=True)
class Gate:
    center: np.ndarray
    scale: np.ndarray
    theta: np.ndarray
    fixed: float
    fit_info: dict

    def weights(self, x):
        w, b, v, c = unpack(self.theta, len(self.center))
        z = (x - self.center) / self.scale
        return expit(np.tanh(z @ w + b) @ v + c)

    def state(self):
        return dict(
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            theta=self.theta.tolist(),
            fixed=self.fixed,
            fit_info=self.fit_info,
        )


def fit(x, nn, local, y):
    n = len(y)
    if (
        x.shape != (n, len(FEATURES))
        or not n
        or nn.shape != (n,)
        or local.shape != (n,)
        or y.shape != (n,)
        or not all(np.isfinite(a).all() for a in (x, nn, local, y))
    ):
        raise ValueError("Check training arrays")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - center) / scale
    residual, delta = local - y, nn - local
    sse0 = float(residual @ residual)
    if sse0 <= 0:
        raise ValueError("Zero local SSE cannot normalize the objective")
    fixed = constant_weight(nn, local, y)
    theta = initialize(z.shape[1], fixed)
    result = minimize(
        loss_grad,
        theta,
        args=(z, delta, residual, sse0),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=MAXITER, maxls=50, ftol=1e-9, gtol=1e-6),
    )
    if not result.success and not (result.status == 1 and result.nit == MAXITER):
        raise ArithmeticError(str(result.message))
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ArithmeticError("Non-finite mixture fit")
    info = dict(
        features=list(FEATURES),
        hidden=WIDTH,
        activation="tanh",
        output="sigmoid",
        penalty=L2,
        seed=SEED,
        max_iter=MAXITER,
        training_n=n,
        n_params=len(theta),
        iterations=int(result.nit),
        loss=float(result.fun),
        status=str(result.message),
        grad_max=float(np.max(np.abs(result.jac))),
        converged=bool(result.success),
    )
    return Gate(center, scale, result.x, fixed, info)
