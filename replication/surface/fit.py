"""Table 2 and the selected-moneyness and maturity cuts in Table 3."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import baselines, network
from ..metrics import score
from ..storage import write_json

HORIZONS = (1, 5, 21)


def split_training(day, seed, inner):
    if not inner:
        return day, None
    # Stress case only. All internal splits are inside the outer training set.
    # Keep the last 15% unused. Do not score it as the paper's testing sample.
    indices = np.random.default_rng(seed).permutation(len(day.y))
    n = len(indices)
    i, j = round(0.70 * n), round(0.85 * n)
    if min(i, j - i, n - j) < 1:
        raise ValueError("Insufficient observations for the internal split")
    return day.subset(indices[:i]), day.subset(indices[i:j])


def fit_split(day, targets, cfg, smile=None):
    seed = cfg.seed + int(day.date.replace("-", ""))
    train, valid = split_training(day, seed, cfg.inner or cfg.inner_control)
    if cfg.inner_control:
        valid = None
    diagnostics = dict(
        train_n=len(train.y),
        validation_n=0 if valid is None else len(valid.y),
        excluded_n=len(day.y) - len(train.y) - (len(valid.y) if valid else 0),
    )
    entries = [
        dict(origin=day.date, test=target.date, horizon=h, predictions={}) for h, target in targets
    ]

    def save(entry, target, key, values):
        entry["predictions"][key] = score(target, values, detail=True)
        if smile is not None and entry["horizon"] == 1 and target.date == "2018-09-17":
            if not smile:
                smile.update(moneyness=target.x[:, 0], tau=target.x[:, 1], market_pp=target.y)
            smile[key] = values.copy()

    if cfg.spline:
        spline, diagnostics["spline"] = baselines.fit_spline(train)
        for (_, target), entry in zip(targets, entries):
            save(entry, target, "spline", spline(target))
    for model in cfg.models:
        base, detail = baselines.daily(model, train, cfg)
        diagnostics[model] = detail
        baseline = []
        for (_, target), entry in zip(targets, entries):
            if model == "heston":
                entry["heston_diagnostics"] = {}
                predicted = base(target, diagnostics=entry["heston_diagnostics"])
            else:
                predicted = base(target)
            baseline.append(predicted)
            save(entry, target, model, predicted)

        # The BS level is constant. With a centered target, fitting IV directly
        # has the same function class and normalized target as BS correction.
        direct = model == "bs"
        y = train.y if direct else train.y - base(train)
        validation = None
        if valid is not None:
            validation = valid.x, (valid.y if direct else valid.y - base(valid))
        for depth in cfg.depths:
            key = f"{model}_nn{depth}"
            net = network.fit(train.x, y, depth, cfg, seed, validation=validation)
            diagnostics[key] = net.info
            for (h, target), level, entry in zip(targets, baseline, entries):
                output = net(target.x)
                if not direct:
                    output += level
                save(entry, target, key, output)
    return entries, diagnostics


def fit_origin(job):
    cfg, day, future, path = job
    result = dict(date=day.date, rows=[], fits={})
    if cfg.split in ("both", "same"):
        inside = day.strike % 10 == 0
        if not inside.any() or inside.all():
            raise ValueError(f"Degenerate strike split at {day.date}")
        rows, details = fit_split(day.subset(inside), [(0, day.subset(~inside))], cfg)
        result["fits"]["same"] = details
        result["rows"].extend(rows)
    if cfg.split in ("both", "future") and future:
        smile = {} if cfg.figure1 else None
        rows, details = fit_split(day, future, cfg, smile)
        if smile:
            destination = path.parent.parent / "private" / "smile_20180917.csv"
            destination.parent.mkdir(exist_ok=True)
            temp = destination.with_suffix(".pending")
            np.savetxt(
                temp,
                np.column_stack(list(smile.values())),
                delimiter=",",
                header=",".join(smile),
                comments="",
            )
            temp.replace(destination)
        result["fits"]["future"] = details
        result["rows"].extend(rows)
    write_json(path, result)
    return day.date


def run(cfg, days, out):
    count = len(days) - int(cfg.split == "future")
    indices = range(count)
    if cfg.pilot:
        indices = np.linspace(0, count - 1, min(count, cfg.pilot), dtype=int)
    folder = out / "dates"
    folder.mkdir(exist_ok=True)
    paths = [folder / f"{days[i].date}.json" for i in indices]

    def pending():
        for i, path in zip(indices, paths):
            if path.is_file():
                continue
            later = (
                []
                if cfg.split == "same"
                else [(h, days[i + h]) for h in HORIZONS if i + h < len(days)]
            )
            yield cfg, days[i], later, path

    if cfg.workers == 1:
        for job in pending():
            print("Saved", fit_origin(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            for day in pool.map(fit_origin, pending(), chunksize=1):
                print("Saved", day, flush=True)
    return paths
