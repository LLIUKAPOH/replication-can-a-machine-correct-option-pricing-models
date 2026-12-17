"""Heston IV calibration for Sections 2.3, 5 and 6 of Almeida et al.

Inputs x = [spot / strike, calendar years], carry = r - q (decimal).
Observed and predicted IVs are annualized percentage points. All Heston
parameters, including an external panel variance, use decimal units.
See HESTON.md for the numerical conventions and limitations.
"""

import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

# Narrower intervals failed on short-dated OTM calls in the stress pilot.
# Hold the same interval/grid fixed across dates, independent of test losses.
DEFAULT_NODES = 1024
DEFAULT_WIDTH = 3.0
_TERMS_PER_BLOCK = 512 * 1024
_CACHE_TERMS = 3 * 1024 * 1024
_PRICE_FLOOR = 1e-12
_NAMES = ("v0", "theta", "kappa", "sigma_v", "rho")
_LOW = np.array([1e-5, 1e-5, 0.05, 0.01, -0.999])
_HIGH = np.array([2.0, 2.0, 50.0, 8.0, 0.999])


def _cf(u, tau, v0, theta, kappa, sigma_v, rho):
    """Characteristic function of log(S_T / F), using the decaying exponential."""
    b = kappa - 1j * rho * sigma_v * u
    w = u * (u + 1j)
    d = np.sqrt(b * b + sigma_v**2 * w)
    # Equivalent to (b - d) / sigma_v**2 without cancellation at small u.
    beta = -w / (b + d)
    g = sigma_v**2 * beta / (b + d)
    decay = np.exp(-d * tau)
    log_ratio = np.log1p(-g * decay) - np.log1p(-g)
    c = kappa * theta * (tau * beta - 2 * log_ratio / sigma_v**2)
    return np.exp(c + v0 * beta * (-np.expm1(-d * tau)) / (1 - g * decay))


def _put_payoff(log_fk, half_width, freq):
    """COS integral of (1 - exp(log_fk + z))_+ in z on [-H,H]."""
    # In the coordinate z + H, the payoff changes sign at H - log(F/K).
    cut = (half_width - log_fk)[:, None]
    u = freq[:, 1:]
    phase = u * cut
    lower = np.exp(-cut)
    coeff = np.empty_like(freq)
    coeff[:, 0] = 0.5 * (cut[:, 0] - 1 + lower[:, 0])  # zero term has half weight
    coeff[:, 1:] = (np.sin(phase) / u - np.cos(phase) + lower) / (1 + u * u)
    return coeff / half_width[:, None]


class _Block:
    """Share transform values across strikes with identical tenor and variance."""

    def __init__(self, log_fk, tau, variance, nodes, cache=False, width_scale=1.0):
        self.log_fk = log_fk
        self.tau = tau
        self.variance = variance
        self.nodes = nodes
        self.width_scale = width_scale
        self.width = width_scale * (0.55 + 1.8 * np.sqrt(tau))
        if np.any(np.abs(log_fk) >= self.width):
            raise ValueError("Strike lies outside the COS interval")
        state = tau if variance is None else np.column_stack((tau, variance))
        _, first, index = np.unique(state, axis=0, return_index=True, return_inverse=True)
        self.first, self.index = first, index.ravel()
        self.freq = (np.pi / (2 * self.width[first, None])) * np.arange(nodes)
        # exp(i * u * H) cycles through four values exactly.
        self.shift = np.array([1, 1j, -1, -1j])[np.arange(nodes) % 4]
        self.coeff = self._payoff() if cache else None

    def _payoff(self):
        if len(self.index) * self.nodes <= _TERMS_PER_BLOCK:
            return _put_payoff(self.log_fk, self.width, self.freq[self.index])
        # Keep the per-fit coefficient cache, but bound temporary trigonometric arrays.
        result = np.empty((len(self.index), self.nodes))
        for s in _slices(np.arange(len(self.index)), self.nodes):
            result[s] = _put_payoff(self.log_fk[s], self.width[s], self.freq[self.index[s]])
        return result

    def price(self, params, limit, stats):
        v0 = params[0] if self.variance is None else self.variance[self.first, None]
        phi = _cf(self.freq, self.tau[self.first, None], v0, *params[-4:])
        weights = (phi * self.shift).real[self.index]
        coeff = self._payoff() if self.coeff is None else self.coeff
        put = np.einsum("ij,ij->i", coeff, weights)
        tail = slice(3 * self.nodes // 4, None)
        change = np.einsum("ij,ij->i", coeff[:, tail], weights[:, tail])
        # Put-call parity. Normalize the OTM premium by discounted min(K, F).
        scale = np.exp(np.minimum(self.log_fk, 0.0))
        premium = (put + np.minimum(np.expm1(self.log_fk), 0.0)) / scale
        if not np.isfinite(premium).all() or not np.isfinite(change).all():
            raise ArithmeticError("Non-finite COS expansion")
        tol = np.maximum(5e-13, 1e-5 * premium)
        bad = (np.abs(change) > tol * scale) | (premium < -5e-13) | (premium >= 1)
        stats["largest_nodes"] = max(stats["largest_nodes"], self.nodes)
        if bad.any():
            if self.nodes >= limit:
                raise ArithmeticError(
                    f"COS tail or no-arbitrage check failed for {bad.sum()} rows at {self.nodes} terms"
                )
            n = min(2 * self.nodes, limit)
            for part in _slices(np.flatnonzero(bad), n):
                state = None if self.variance is None else self.variance[part]
                refined = _Block(
                    self.log_fk[part], self.tau[part], state, n, width_scale=self.width_scale
                )
                premium[part] = refined.price(params, limit, stats)
        # Exact zero or very small roundoff in a wing has no stable numerical IV.
        stats["price_floor_rows"] += int(np.count_nonzero(premium < _PRICE_FLOOR))
        return np.maximum(premium, _PRICE_FLOOR)


def _slices(indices, nodes):
    size = max(1, _TERMS_PER_BLOCK // nodes)
    for i in range(0, len(indices), size):
        yield indices[i : i + size]


def _invert(log_fk, premium, initial):
    """Safeguarded Newton iterations on total standard deviation, not annual IV."""
    a = np.abs(log_fk)
    multiplier = np.exp(a)
    lo = np.zeros_like(a)
    hi = np.full_like(a, 24.0)
    s = np.clip(initial, 1e-5, 12.0)
    active = np.arange(len(s))
    for _ in range(70):
        current = s[active]
        d = 0.5 * current - a[active] / current
        value = ndtr(d) - multiplier[active] * ndtr(d - current)
        diff = value - premium[active]
        vega = np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)
        finished = (np.abs(diff) <= 1e-10 * vega) | (hi[active] - lo[active] <= 1e-10)
        if finished.all():
            return s
        keep = ~finished
        active = active[keep]
        diff, current, vega = diff[keep], current[keep], vega[keep]
        lo[active] = np.where(diff < 0.0, current, lo[active])
        hi[active] = np.where(diff > 0.0, current, hi[active])
        trial = current - diff / np.maximum(vega, 1e-100)
        inside = (trial > lo[active]) & (trial < hi[active])
        s[active] = np.where(inside, trial, 0.5 * (lo[active] + hi[active]))
    raise ArithmeticError(f"IV inversion failed for {len(active)} quotes")


class _Surface:
    def __init__(self, x, carry, variance, nodes, width_scale=DEFAULT_WIDTH, *, cache=False):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.all(np.isfinite(x) & (x > 0)):
            raise ValueError("Expected N by 2 positive finite [S/K, tau] coordinates")
        if not isinstance(nodes, (int, np.integer)) or not 32 <= nodes <= 16384:
            raise ValueError("Use an integer COS grid size between 32 and 16384")
        self.nodes, self.size = int(nodes), len(x)
        if not np.isfinite(width_scale) or width_scale <= 0:
            raise ValueError("Positive COS width multiplier required")
        self.width_scale = width_scale
        self.tau = x[:, 1]
        rate = np.broadcast_to(np.asarray(carry, dtype=float), (self.size,))
        if not np.isfinite(rate).all():
            raise ValueError("Non-finite net carry")
        self.log_fk = np.log(x[:, 0]) + self.tau * rate
        self.panel = variance is not None
        if self.panel:
            variance = np.asarray(variance, dtype=float)
            if variance.shape != (self.size,) or not np.all(
                np.isfinite(variance) & (variance >= 0)
            ):
                raise ValueError("Expected a nonnegative observation-level spot variance vector")
        self.variance = variance
        self.cached = None
        if cache and self.size * self.nodes <= _CACHE_TERMS:
            self.cached = _Block(
                self.log_fk,
                self.tau,
                variance,
                self.nodes,
                cache=True,
                width_scale=self.width_scale,
            )

    def evaluate(self, params):
        params = np.asarray(params, dtype=float)
        dimension = 4 if self.panel else 5
        if (
            params.shape != (dimension,)
            or not np.all(np.isfinite(params))
            or np.any(params[:-1] <= 0)
            or abs(params[-1]) >= 1
        ):
            raise ValueError("Bad Heston parameters or mismatch with supplied variance")
        stats = {"largest_nodes": 0, "price_floor_rows": 0}
        limit = 16384
        v0 = self.variance if self.panel else params[0]
        theta, kappa = params[-4:-2]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.cached is not None:
                premium = self.cached.price(params, limit, stats)
            else:
                premium = np.empty(self.size)
                for idx in _slices(np.arange(self.size), self.nodes):
                    state = self.variance[idx] if self.panel else None
                    block = _Block(
                        self.log_fk[idx],
                        self.tau[idx],
                        state,
                        self.nodes,
                        width_scale=self.width_scale,
                    )
                    premium[idx] = block.price(params, limit, stats)
            integrated = theta * self.tau + (v0 - theta) * (-np.expm1(-kappa * self.tau)) / kappa
            total_sd = _invert(self.log_fk, premium, np.sqrt(np.maximum(integrated, 0.0)))
            return 100 * total_sd / np.sqrt(self.tau), stats


def predict(
    x,
    carry,
    params,
    *,
    variance=None,
    nodes=DEFAULT_NODES,
    width_scale=DEFAULT_WIDTH,
    diagnostics=None,
):
    """Return annualized Heston IV in percentage points for every requested row."""
    predicted, stats = _Surface(x, carry, variance, nodes, width_scale).evaluate(params)
    if diagnostics is not None:
        diagnostics.update(stats, nodes=int(nodes), width_scale=float(width_scale))
    if stats["price_floor_rows"]:
        warnings.warn(
            f"Heston premium floor applied to {stats['price_floor_rows']} predictions",
            RuntimeWarning,
            stacklevel=2,
        )
    return predicted


def fit(
    x,
    carry,
    y,
    *,
    variance=None,
    nodes=DEFAULT_NODES,
    max_nfev=100,
    width_scale=DEFAULT_WIDTH,
    start="default",
):
    """Fit one day (free v0) or a full panel (supplied variance) with equal quote weights."""
    surface = _Surface(x, carry, variance, nodes, width_scale, cache=True)
    target = np.asarray(y, dtype=float)
    if target.shape != (surface.size,) or not np.all(np.isfinite(target) & (target > 0)):
        raise ValueError("Expected one positive finite IV in percentage points per row")
    start_idx = int(surface.panel)
    if surface.size < len(_NAMES) - start_idx:
        raise ValueError("Fewer calibration quotes than Heston parameters")
    atm = np.abs(surface.log_fk) <= 0.025
    sample = target[atm] if np.any(atm) else target
    level = float(np.clip((np.median(sample) / 100) ** 2, 0.0025, 0.5))
    starts = {
        "default": [level, level, 3.0, 0.50, -0.65],
        "slow": [level, 0.04, 1.0, 0.30, -0.45],
        "fast": [level, 0.025, 6.0, 0.85, -0.80],
    }
    if start not in starts:
        raise ValueError("Unknown Heston initialization")
    initial = np.array(starts[start])[start_idx:]
    invalid = 0

    def residual(params):
        nonlocal invalid
        try:
            return surface.evaluate(params)[0] - target
        except ArithmeticError:
            # A trial can leave the region resolved by the COS grid. Reject it
            # as a whole. An invalid initial or final fit must always raise.
            if np.array_equal(params, initial):
                raise
            invalid += 1
            return np.full_like(target, 1e5)

    result = least_squares(
        residual,
        initial,
        bounds=(_LOW[start_idx:], _HIGH[start_idx:]),
        method="trf",
        x_scale="jac",
        max_nfev=max_nfev,
    )
    if not result.success or not np.isfinite(result.cost):
        raise RuntimeError(
            f"Heston least squares failed after {result.nfev} evaluations: {result.message}"
        )
    fitted, diagnostics = surface.evaluate(result.x)
    diagnostics.update(
        parameter_order=list(_NAMES[start_idx:]),
        initial=initial.tolist(),
        params=result.x.tolist(),
        active_bounds=result.active_mask.tolist(),
        nfev=int(result.nfev),
        invalid_trials=invalid,
        optimality=float(result.optimality),
        status=int(result.status),
        message=str(result.message),
        nodes=surface.nodes,
        width_scale=float(width_scale),
        start=start,
        review_required=bool(
            invalid or np.any(result.active_mask) or diagnostics["price_floor_rows"]
        ),
        train_ivrmse_pp=float(np.sqrt(np.mean((fitted - target) ** 2))),
    )
    return result.x.copy(), diagnostics
