"""Report fitted structural models, including failed-budget retries, by origin."""

from ..report import table
from ..storage import read_json, write_json


def export_calibrations(paths, folder, budget):
    rows, exceptions = [], []
    for path in paths:
        run = read_json(path)
        for split, fit in run["fits"].items():
            retried = {}
            for name in ("cw", "heston"):
                if name not in fit:
                    continue
                model = fit[name]
                bounds = [
                    f"{parameter}={'lower' if sign < 0 else 'upper'}"
                    for parameter, sign in zip(
                        model["parameter_order"], model["active_bounds"], strict=True
                    )
                    if sign
                ]
                invalid = model.get("invalid_trials", 0)
                floors = model.get("price_floor_rows", 0)
                if model["status"] <= 0:
                    raise ArithmeticError(f"Unsuccessful {name} fit on {run['date']}")
                rows.append(
                    dict(
                        origin=run["date"],
                        split=split,
                        model=name,
                        nfev=model["nfev"],
                        status=model["status"],
                        active_bounds=" ".join(bounds),
                        invalid_trials=invalid,
                        price_floor_rows=floors,
                        largest_nodes=model.get("largest_nodes"),
                        train_ivrmse_pp=model.get("train_ivrmse_pp"),
                        review_required=bool(
                            bounds or invalid or floors or model.get("review_required")
                        ),
                        initial_max_nfev=model.get("initial_max_nfev", budget),
                        retry_max_nfev=model.get("retry_max_nfev"),
                    )
                )
                if "retry_max_nfev" in model:
                    retried[split] = model
            if retried:
                exceptions.append(dict(origin=run["date"], model="cw", retry=retried))
    table(folder / "calibrations.csv", rows)
    write_json(folder / "exceptions.json", exceptions)
