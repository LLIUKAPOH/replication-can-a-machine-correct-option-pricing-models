"""Four section-5 models. All user-facing IVs are in percentage points."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from . import heston


def quadratic(x):
    m, tau = x.T
    return np.column_stack([np.ones(len(x)), m, m * m, tau, tau * tau, m * tau])


def cw_coefficients(x, params):
    """Coefficients of the quadratic in variance, equation (7)."""
    v, drift, w, eta, rho = params
    k = -np.log(x[:, 0])
    tau = x[:, 1]
    discount = np.exp(-eta * tau)
    load = discount * w
    cov = load * rho * np.sqrt(v)
    a = 0.25 * (load * tau) ** 2
    b = 1 - 2 * discount * drift * tau - cov * tau
    c = v + 2 * cov * k + (load * k) ** 2
    return a, b, c


def cw_iv(x, params):
    a, b, c = cw_coefficients(x, params)
    root = np.sqrt(b * b + 4 * a * c)
    positive = b >= 0
    var = np.empty_like(b)
    var[positive] = 2 * c[positive] / (root[positive] + b[positive])
    var[~positive] = (root[~positive] - b[~positive]) / (2 * a[~positive])
    if (var <= 0).any() or not np.isfinite(var).all():
        raise ArithmeticError("Invalid CW root")
    return 100 * np.sqrt(var)


def cw_fit(x, y, max_nfev):
    variance = (y / 100) ** 2
    near = np.abs(x[:, 0] - 1) <= 0.025
    v0 = float(np.clip(np.median(variance[near] if near.any() else variance), 0.001, 1.0))

    def residual(p):
        a, b, c = cw_coefficients(x, p)
        return a * variance**2 + b * variance - c

    fit = least_squares(
        residual,
        [v0, 0.0, 1.0, 2.0, -0.6],
        x_scale="jac",
        bounds=([1e-6, -50.0, 1e-5, 0.0, -0.9999], [2.0, 50.0, 50.0, 100.0, 0.9999]),
        max_nfev=max_nfev,
    )
    if not fit.success or not np.isfinite(fit.cost):
        raise ArithmeticError(f"Carr-Wu calibration failed: {fit.message}")
    return fit.x, dict(
        parameter_order=["v", "drift", "w", "eta", "rho"],
        params=fit.x.tolist(),
        nfev=int(fit.nfev),
        cost=float(fit.cost),
        active_bounds=fit.active_mask.tolist(),
        status=int(fit.status),
    )


def spline_basis(x):
    """Fixed cubic tensor basis. Boundaries are the published moneyness and tenor ranges."""

    def basis(z, lo, hi, internal):
        knots = np.r_[[lo] * 4, internal, [hi] * 4]
        return BSpline.design_matrix(z, knots, k=3, extrapolate=False).toarray()

    m = basis(x[:, 0], 0.8, 1.6, [0.9, 0.97, 1.03, 1.10])
    t = basis(x[:, 1], 20 / 365, 240 / 365, np.array([60, 120, 180]) / 365)
    return np.einsum("ij,ik->ijk", m, t).reshape(len(x), -1)


def fit_spline(day):
    """Auxiliary smooth baseline with a fixed penalty on second differences."""
    x = spline_basis(day.x)
    penalty = np.vstack(
        [
            np.kron(np.diff(np.eye(8), n=2, axis=0), np.eye(7)),
            np.kron(np.eye(8), np.diff(np.eye(7), n=2, axis=0)),
        ]
    )
    alpha = 1e-4
    gram = x.T @ x / len(x) + alpha * (penalty.T @ penalty) + 1e-10 * np.eye(x.shape[1])
    params = np.linalg.solve(gram, x.T @ day.y / len(x))
    return lambda d: spline_basis(d.x) @ params, dict(alpha=alpha, params=params.tolist())


def origin_carry(day, years):
    """Median per observed tenor, linear interpolation, constant outside tenor support."""
    tenors = np.unique(day.x[:, 1])
    curve = [np.median(day.carry[day.x[:, 1] == t]) for t in tenors]
    return np.interp(years, tenors, curve)


def daily(model, day, cfg):
    if model == "bs":
        level = float(day.y.mean())
        return lambda d: np.full(len(d.y), level), dict(level=level)
    if model == "ahbs":
        beta, _, rank, _ = np.linalg.lstsq(quadratic(day.x), day.y, rcond=None)
        if rank < 6:
            raise ArithmeticError(f"AHBS design is rank deficient on {day.date}")
        return lambda d: quadratic(d.x) @ beta, dict(beta=beta.tolist())
    if model == "cw":
        # One observed non-convergence in the full daily sample. Keep the
        # original budget everywhere else, and never branch on test errors.
        try:
            params, info = cw_fit(day.x, day.y, cfg.max_nfev)
        except ArithmeticError as exc:
            if not (
                day.date == "2016-06-23"
                and cfg.max_nfev == 100
                and "maximum number of function evaluations" in str(exc).lower()
            ):
                raise
            params, info = cw_fit(day.x, day.y, 300)
            info.update(
                initial_max_nfev=100, retry_max_nfev=300, reason=str(exc), review_required=True
            )
        return lambda d: cw_iv(d.x, params), info
    if model == "heston":
        params, info = heston.fit(
            day.x,
            day.carry,
            day.y,
            nodes=cfg.nodes,
            max_nfev=cfg.max_nfev,
            width_scale=cfg.width_scale,
            start=cfg.heston_start,
        )

        def predict(d, diagnostics=None):
            freeze = cfg.carry == "origin" and d.date != day.date
            carry = origin_carry(day, d.x[:, 1]) if freeze else d.carry
            if diagnostics is not None:
                diagnostics["carry_source"] = "origin" if freeze else "contemporaneous"
            return heston.predict(
                d.x,
                carry,
                params,
                nodes=cfg.nodes,
                width_scale=cfg.width_scale,
                diagnostics=diagnostics,
            )

        return predict, info
    raise ValueError(model)
