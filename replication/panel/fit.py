"""Section 6. Conditioning on contemporaneous information, not a trading forecast."""

import numpy as np

from .. import heston, network
from ..data import CUT, FEATURES, read_controls
from ..metrics import characteristics, score
from ..storage import read_json, write_json

# Feature order follows Appendix A. Moneyness and tenor are always last.
EXTRA = {"vix": ("vix",), "reduced": ("vix", "epu", "delta_term_pp", "delta_credit_pp")}
for omitted in FEATURES:
    EXTRA["no_" + omitted] = tuple(f for f in FEATURES if f != omitted)
SETS = {"nn3": (), "nn3f": FEATURES, **EXTRA}


def date_weights(counts):
    counts = np.asarray(counts, dtype=int)
    if not len(counts) or np.any(counts < 1):
        raise ValueError("Every training date must contain at least one quote")
    return np.repeat(1.0 / (len(counts) * counts), counts)


def prepare(days, cfg):
    controls, variance, flagged = read_controls(days, cfg.controls)
    dates = np.array([day.date for day in days])
    i, j = np.flatnonzero(dates < CUT), np.flatnonzero(dates >= CUT)
    if (len(i), len(j)) != (503, 375):
        raise ValueError("Review the training or evaluation calendar")
    if cfg.timing in ("lagged", "current-matched"):
        i = i[1:]  # both arms exclude the first date lacking a previous session
    if cfg.pilot:
        i = i[np.linspace(0, len(i) - 1, min(len(i), cfg.pilot), dtype=int)]
        j = j[np.linspace(0, len(j) - 1, min(len(j), cfg.pilot), dtype=int)]
    use = np.r_[i, j]
    source = use - int(cfg.timing == "lagged")
    if np.any(source < 0) or np.any(source > use):
        raise ValueError("Invalid source date for panel controls")
    chosen = [days[k] for k in use]
    counts = np.array([len(day.y) for day in chosen])
    train_n = int(counts[: len(i)].sum())
    return (
        chosen,
        train_n,
        date_weights(counts[: len(i)]),
        flagged[source],
        dates[source],
        np.repeat(controls[source], counts, axis=0),
        np.repeat(variance[source], counts),
    )


def design(key, x, controls):
    names = SETS[key]
    if not names:
        return x
    columns = [FEATURES.index(name) for name in names]
    return np.column_stack([controls[:, columns], x])


def importance(net, x, y, base, names):
    """Figure 2 style changes in pooled IVRMSE, holding the network fixed."""
    original = np.sqrt(np.mean((y - base - net(x)) ** 2))
    results = {}
    changed = x.copy()
    for k, name in enumerate(names):
        stats = {}
        for rule, value in [("zero_raw", 0.0), ("zero_scaled", net.center[k])]:
            changed[:, k] = value
            rmse = np.sqrt(np.mean((y - base - net(changed)) ** 2))
            stats[rule] = float(rmse - original)
        changed[:, k] = x[:, k]
        results[name] = stats
    return results


def get_baseline(model, path, cfg, n, x, y, carry, variance, days):
    if not path.exists():
        if model == "bs":
            info = dict(level=float(y[:n].mean()))
        else:
            _, info = heston.fit(
                x[:n],
                carry[:n],
                y[:n],
                variance=variance[:n],
                nodes=cfg.nodes,
                max_nfev=cfg.max_nfev,
                width_scale=cfg.width_scale,
                start=cfg.heston_start,
            )
        write_json(path, info)
    info = read_json(path)
    if model == "bs":
        return np.full_like(y, info["level"]), {}
    baseline, diagnostics = np.empty_like(y), {}
    offset = 0
    for day in days:
        s = slice(offset, offset + len(day.y))
        diagnostics[day.date] = dict(carry_source="contemporaneous")
        baseline[s] = heston.predict(
            x[s],
            carry[s],
            np.asarray(info["params"]),
            variance=variance[s],
            nodes=cfg.nodes,
            width_scale=cfg.width_scale,
            diagnostics=diagnostics[day.date],
        )
        offset += len(day.y)
    if offset != len(y):
        raise ValueError("Heston dates do not align with market data")
    return baseline, diagnostics


def daily_scores(days, flagged, sources, output, name, numerics):
    rows = []
    offset = 0
    for day, flag, source in zip(days, flagged, sources, strict=True):
        prediction = output[offset : offset + len(day.y)]
        offset += len(day.y)
        diagnostic = score(day, prediction, detail=True)
        diagnostic["shape"] = characteristics(day, prediction)
        row = dict(
            test=day.date,
            control_date=str(source),
            flagged=bool(flag),
            predictions={name: diagnostic},
        )
        if name == "heston":
            row["heston_diagnostics"] = numerics[day.date]
        rows.append(row)
    if len(output) != offset:
        raise ValueError("Predictions do not align to panel")
    return rows


def run(cfg, days, out):
    days, n, weights, flagged, sources, controls, variance = prepare(days, cfg)
    x = np.concatenate([d.x for d in days])
    y = np.concatenate([d.y for d in days])
    carry = np.concatenate([d.carry for d in days])
    paths = []
    folder = out / "models"
    folder.mkdir(exist_ok=True)
    for model in cfg.models:
        calibration = folder / f"{model}_parameters.json"
        baseline, numerics = get_baseline(model, calibration, cfg, n, x, y, carry, variance, days)
        target = y[:n] - baseline[:n]
        for variant in ("base", "nn3", "nn3f", *cfg.extra):
            key = model if variant == "base" else f"{model}_{variant}"
            path = folder / f"{key}.json"
            paths.append(path)
            if path.exists():
                continue
            record = dict(
                name=key, train_n=n, test_n=len(y) - n, calibration=read_json(calibration)
            )
            if variant == "base":
                predicted = baseline
            else:
                inputs = design(variant, x, controls)
                names = (*SETS[variant], "moneyness", "tau")
                net = network.fit(inputs[:n], target, 3, cfg, cfg.seed, weight=weights)
                record.update(features=names, training=net.info)
                predicted = baseline + net(inputs)
                if variant == "nn3f" and cfg.importance:
                    record["importance"] = importance(net, inputs[n:], y[n:], baseline[n:], names)
            record["rows"] = daily_scores(days, flagged, sources, predicted, key, numerics)
            write_json(path, record)
            print("Saved", key, flush=True)
    return paths
