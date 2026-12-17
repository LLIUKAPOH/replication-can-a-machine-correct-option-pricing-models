"""Independently reconstruct the nine primary model comparisons."""

from math import erfc, fsum, sqrt

from .samples import compare, pooled, require, rows

# Family, sample, reference, alternative. H5 uses the paired subset only.
TESTS = {
    "H1": ("surface", "1", "ahbs", "ahbs_nn3"),
    "H2": ("surface", "1", "bs_nn3", "ahbs_nn3"),
    "H3a": ("surface", "1", "ahbs_nn1", "ahbs_nn3"),
    "H3b": ("surface", "1", "ahbs_nn5", "ahbs_nn3"),
    "H4_BS": ("panel", "panel", "bs_nn3", "bs_nn3f"),
    "H4_Heston": ("panel", "panel", "heston_nn3", "heston_nn3f"),
    "H5_ahbs_nn3": ("H5", "paired", "ahbs_nn3", "adaptive"),
    "H5_linear": ("H5", "paired", "linear", "adaptive"),
    "H5_fixed": ("H5", "paired", "fixed", "adaptive"),
}


def paired(left, right, lag=5):
    """HAC variance via rolling sums, equivalent to Bartlett autocovariances."""
    dates = sorted(left)
    require(dates == sorted(right) and len(dates) > lag >= 0, "Unpaired dates or invalid lag")
    require(all(left[d].n == right[d].n for d in dates), "Different daily counts")
    n, a, a_mae = pooled(left)
    _, b, b_mae = pooled(right)
    changes = [left[d].sse - right[d].sse for d in dates]
    delta = fsum(changes) / n

    # Zero padding gives each squared score unit weight. A cross-product at
    # distance j appears in lag + 1 - j overlapping windows of length lag + 1.
    scores = [change - left[d].n * delta for change, d in zip(changes, dates)]
    padded = [0.0] * lag + scores + [0.0] * lag
    span = lag + 1
    variance = fsum(fsum(padded[i : i + span]) ** 2 for i in range(len(dates) + lag)) / span
    require(variance > 0 and a > 0, "Degenerate loss differential")
    se = sqrt(variance) / n
    z = delta / se
    return dict(
        days=len(dates),
        n=n,
        baseline_ivrmse_pp=a,
        alternative_ivrmse_pp=b,
        delta_ivrmse_pp=a - b,
        reduction_pct_of_baseline=100 * (1 - b / a),
        delta_ivmae_pp=a_mae - b_mae,
        lag=lag,
        delta_mse=delta,
        se=se,
        z=z,
        ci_lo_pp2=delta - 1.96 * se,
        ci_hi_pp2=delta + 1.96 * se,
        p=erfc(abs(z) / sqrt(2)),
        days_b_better=sum(v > 0 for v in changes),
    )


def holm(raw):
    ordered = sorted(raw, key=raw.get)
    out = {}
    bound = 0.0
    for i, key in enumerate(ordered):
        bound = min(1.0, max(bound, raw[key] * (len(ordered) - i)))
        out[key] = bound
    return out


def verify_tests(source, data):
    records = list(rows(source / "inference" / "hypotheses_joint.csv"))
    for row in rows(source / "contribution" / "h5" / "primary.csv"):
        require(row["main"] == "True" and row["sample"] == "paired", "Wrong H5 test")
        row.update(
            hypothesis="H5_" + row["reference"],
            family="H5",
            baseline=row["reference"],
            ci_lo_pp2=row["low95_pp2"],
            ci_hi_pp2=row["high95_pp2"],
        )
        records.append(row)
    saved = {r["hypothesis"]: r for r in records}
    require(len(records) == len(TESTS) and saved.keys() == TESTS.keys(), "Incorrect set of tests")

    computed = {}
    for key, (family, sample, a, b) in TESTS.items():
        row = saved[key]
        require(
            (row["family"], row["baseline"], row["alternative"]) == (family, a, b),
            f"Different models or family in {key}",
        )
        if family != "H5":
            require(
                row["primary"] == row["family_complete"] == row["all_six_complete"] == "True",
                f"Incomplete inference for {key}",
            )
        stats = paired(data[sample, a], data[sample, b])
        compare(row, **stats)
        computed[key] = dict(hypothesis=key, family=family, baseline=a, alternative=b, **stats)

    global_p = holm({k: r["p"] for k, r in computed.items() if r["family"] != "H5"})
    for name in ("surface", "panel", "H5"):
        adjusted = holm({k: r["p"] for k, r in computed.items() if r["family"] == name})
        for key, p in adjusted.items():
            row = computed[key]
            reject = p <= 0.05
            compare(saved[key], holm_p=p)
            require(saved[key]["reject_5pct"] == str(reject), f"Inconsistent decision in {key}")
            gain = reject and row["delta_mse"] > 0
            flag = "supports_gain" if name == "H5" else "alternative_better_5pct"
            require(saved[key][flag] == str(gain), f"Inconsistent direction in {key}")
            if key in global_p:
                compare(saved[key], holm_all_six_p=global_p[key])
                overall = global_p[key] <= 0.05 and row["delta_mse"] > 0
                require(
                    saved[key]["alternative_better_all_six"] == str(overall),
                    f"Inconsistent six-test decision in {key}",
                )
            row.update(
                holm_p=p, holm_all_six_p=global_p.get(key), reject_5pct=reject, supports_gain=gain
            )
    return list(computed.values())
