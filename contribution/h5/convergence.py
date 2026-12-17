"""Training-only sensitivity after the primary 300-iteration cap was hit.

Keep the primary gate unchanged. Continue from its last weights with a fresh
L-BFGS history and the same objective, before looking at any holdout loss.
"""

import json

import numpy as np
from scipy.optimize import minimize

from .batch import save_json
from .daily import HERE, calendar, checksum
from .fit import FROZEN, OUT, cross_sections, load_gate, training_arrays
from .gate import Gate, loss_grad

CHECK = OUT / "gate_continued.json"
LIMIT = 3000


def load_continued():
    record = json.loads(CHECK.read_text())
    if record["parent"] != checksum(FROZEN) or record["code"] != checksum(HERE / "convergence.py"):
        raise ValueError("Continuation does not match the frozen gate")
    model = load_gate()
    return Gate(
        model.center, model.scale, np.asarray(record["theta"]), model.fixed, record["fit_info"]
    )


def main():
    model = load_gate()
    if CHECK.exists():
        print(load_continued().fit_info)
        return
    x, nn, linear, y = training_arrays(cross_sections(calendar(), early=True))
    z = (x - model.center) / model.scale
    residual = linear - y
    args = z, nn - linear, residual, float(residual @ residual)
    initial = loss_grad(model.theta, *args)[0]
    if not np.isclose(initial, model.fit_info["loss"], atol=1e-11, rtol=1e-10):
        raise ValueError("Cannot reproduce the original training loss")
    result = minimize(
        loss_grad,
        model.theta.copy(),
        args=args,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=LIMIT, maxls=50, ftol=1e-9, gtol=1e-6),
    )
    if not np.isfinite(result.fun) or result.fun > initial + 1e-10:
        raise ArithmeticError(str(result.message))
    info = dict(
        extra_iterations=int(result.nit),
        max_extra=LIMIT,
        loss=float(result.fun),
        initial=initial,
        grad_max=float(np.max(np.abs(result.jac))),
        converged=bool(result.success),
        status=str(result.message),
    )
    save_json(
        CHECK,
        dict(
            parent=checksum(FROZEN),
            code=checksum(HERE / "convergence.py"),
            theta=result.x.tolist(),
            fit_info=info,
        ),
    )
    print(info, checksum(CHECK))


if __name__ == "__main__":
    main()
