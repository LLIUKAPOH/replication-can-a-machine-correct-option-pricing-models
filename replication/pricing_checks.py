"""Independent numerical controls for future preflight. Never imported by production fits."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre

from . import baselines, heston


def cw_reference(x, params):
    """Equation (7), scalar root search in decimal volatility."""
    variance, drift, vol, decay, correlation = params
    values = []
    for ratio, t in x:
        k = np.log(1.0 / ratio)
        damp = np.exp(-decay * t)

        def equation(sigma):
            return (
                0.25 * np.exp(-2 * decay * t) * vol**2 * t**2 * sigma**4
                + (1 - 2 * damp * drift * t - damp * vol * correlation * np.sqrt(variance) * t)
                * sigma**2
                - variance
                - 2 * damp * vol * correlation * np.sqrt(variance) * k
                - np.exp(-2 * decay * t) * vol**2 * k**2
            )

        values.append(100 * brentq(equation, 0.0, 10.0, xtol=1e-14))
    return np.array(values)


def check_cw():
    x = np.array(
        [
            [m, d / 365]
            for d in (20, 45, 75, 120, 180, 240)
            for m in (0.82, 0.92, 0.97, 1.0, 1.04, 1.20, 1.45)
        ]
    )
    params = [0.027, 0.1, 1.1, 1.9, -0.6]
    target = cw_reference(x, params)
    np.testing.assert_allclose(baselines.cw_iv(x, params), target, atol=1e-9, rtol=0)
    # Exercise the negative linear coefficient as well.
    stress = [0.04, 2.0, 2.0, 0.1, -0.3]
    np.testing.assert_allclose(
        baselines.cw_iv(x, stress), cw_reference(x, stress), atol=1e-8, rtol=0
    )
    fitted, _ = baselines.cw_fit(x, target, 200)
    np.testing.assert_allclose(cw_reference(x, fitted), target, atol=0.001, rtol=0)


def lewis_reference(x, carry, variance, params, order=64):
    """Lewis inversion via numerical Riccati ODEs and a separate Black root solver.

    Let m=log(F/K) and Y=log(S_T/F). Discount cancels in the ratio of the
    OTM option to discounted min(F,K). Use min(exp(z),1) = exp(z/2-|z|/2)
    for z=m+Y. The resulting transform is evaluated at u-i/2.
    """
    theta, kappa, sigma, rho = params
    nodes, weights = roots_legendre(order)
    grid = [0.0, 2.0, 8.0, 32.0, 64.0, 128.0, 256.0, 512.0, 768.0]
    u = np.concatenate([0.5 * ((b - a) * nodes + b + a) for a, b in zip(grid, grid[1:])])
    w = np.concatenate([0.5 * (b - a) * weights for a, b in zip(grid, grid[1:])])
    z = u - 0.5j

    def riccati(_, state):
        b = state[len(u) :]
        return np.r_[
            kappa * theta * b,
            0.5 * sigma**2 * b**2 + (1j * z * rho * sigma - kappa) * b - 0.5 * (z * z + 1j * z),
        ]

    terms, inverse = np.unique(x[:, 1], return_inverse=True)
    solution = solve_ivp(
        riccati,
        (0.0, terms[-1]),
        np.zeros(2 * len(u), dtype=complex),
        method="DOP853",
        t_eval=terms,
        rtol=2e-11,
        atol=1e-13,
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    a, b = np.split(solution.y.T, 2, axis=1)
    iv, premiums = [], []
    for (m, t), r, v, j in zip(x, carry, variance, inverse.ravel(), strict=True):
        f = np.log(m) + t * r
        phi = np.exp(a[j] + v * b[j])
        integral = w @ ((np.exp(1j * f * u) * phi).real / (u**2 + 0.25))
        premium = 1 - np.exp(0.5 * abs(f)) * integral / np.pi
        if not 1e-9 < premium < 1:
            raise ArithmeticError("Ill-conditioned independent reference premium")

        def black(s):
            d1 = f / s + s / 2
            d2 = d1 - s
            if f < 0:
                return ndtr(d1) - np.exp(-f) * ndtr(d2)
            return ndtr(-d2) - np.exp(f) * ndtr(-d1)

        sd = brentq(lambda s: black(s) - premium, 1e-10, 10.0, xtol=1e-13)
        iv.append(100 * sd / np.sqrt(t))
        premiums.append(premium)
    return np.array(iv), np.array(premiums)


def check_heston():
    # Fang & Oosterlee (2009), (53), Tables 4 and 5, S=K=100 and r=q=0.
    p = np.array([0.0175, 0.0398, 1.5768, 0.5751, -0.5711])
    coords = np.array([[1.0, 1.0], [1.0, 10.0]])
    for nodes, width in ((256, 1.0), (512, 1.0), (512, 1.5)):
        daily = heston.predict(coords, 0.0, p, nodes=nodes, width_scale=width)
        panel = heston.predict(
            coords, 0.0, p[1:], variance=np.full(2, p[0]), nodes=nodes, width_scale=width
        )
        np.testing.assert_allclose(panel, daily, atol=1e-9)
        call = 100 * (2 * ndtr(0.5 * daily / 100 * np.sqrt(coords[:, 1])) - 1)
        np.testing.assert_allclose(call, [5.785155450, 22.318945791], atol=5e-4, rtol=0)

    # Keep the shortest wings inside a region with identifiable IV.
    x = np.array(
        [[m, d / 365] for d in (20, 60, 120, 240) for m in (0.93, 0.97, 1.0, 1.04, 1.12)]
        + [[0.8, 240 / 365], [1.6, 240 / 365]]
    )
    carry = np.resize([-0.012, 0.016, 0.007], len(x))
    p = np.array([0.045, 0.04, 2.0, 0.32, -0.55])
    for panel in (False, True):
        var = np.resize([0.035, 0.055, 0.045], len(x)) if panel else np.full(len(x), p[0])
        iv, price = lewis_reference(x, carry, var, p[1:])
        refined, refined_price = lewis_reference(x, carry, var, p[1:], order=96)
        np.testing.assert_allclose(refined, iv, atol=1e-5, rtol=0)
        np.testing.assert_allclose(refined_price, price, atol=5e-11, rtol=0)
        m = np.log(x[:, 0]) + x[:, 1] * carry
        recovered = heston._invert(m, price, np.full(len(x), 0.2))
        np.testing.assert_allclose(100 * recovered / np.sqrt(x[:, 1]), iv, atol=1e-6, rtol=0)
        model = p[1:] if panel else p
        supplied = var if panel else None
        for nodes, width in ((256, 1.0), (512, 1.0), (512, 1.5)):
            stats = {}
            predicted = heston.predict(
                x,
                carry,
                model,
                variance=supplied,
                nodes=nodes,
                width_scale=width,
                diagnostics=stats,
            )
            if stats["price_floor_rows"]:
                raise AssertionError("Unexpected floor in the independent reference grid")
            np.testing.assert_allclose(predicted, iv, atol=0.002, rtol=0)
        params, info = heston.fit(
            x, carry, iv, variance=supplied, nodes=512, width_scale=1.5, max_nfev=200
        )
        verified, _ = lewis_reference(
            x, carry, var if panel else np.full(len(x), params[0]), params[-4:]
        )
        if info["train_ivrmse_pp"] > 0.002 or np.sqrt(np.mean((verified - iv) ** 2)) > 0.002:
            raise AssertionError("Heston failed independent IV recalibration")
