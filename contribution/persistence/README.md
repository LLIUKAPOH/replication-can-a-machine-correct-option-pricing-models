# Yesterday’s IV for the same contract

When a contract appears in two consecutive sessions, its last observed IV provides a simple forecast. We compare it with AHBS + NN3 evaluated at the initial day’s spot price and the known remaining maturity on the next trading day. The [audit](../../data_tools/audit.py) checks that the contract identifier, strike and other contract terms match across dates.

Across 875,333 pairs on 877 dates, IVRMSE was 0.77488 percentage points for the last observed IV and 0.76247 for AHBS + NN3. The 1.60% reduction was statistically insignificant (z = 1.555, Holm-adjusted p = 0.11993). Contracts enter the sample only if they pass the filters on both days. The comparison therefore measures forecast accuracy for contracts that remain in the sample.

Run `python reproduce.py persistence` to estimate three scenarios. Each scenario has its own Holm adjustment across two tests, one for the one-session surface transfer and the other for the matched-contract forecast.

| Scenario | Midpoint cutoff | Random seed |
|---|---|---:|
| `strict_42` | > 0.125 | 42 |
| `strict_123` | > 0.125 | 123 |
| `inclusive_42` | ≥ 0.125 | 42 |

This earlier network specification uses its own SCG settings. For this experiment, use the `matched` rows in the [summary](../../results/contribution/persistence/robustness.csv). The `nn3_target_spot` field in the individual reports is a diagnostic that uses the future spot price. The primary forecast excludes that input. For H1–H4, use the [final tests](../../results/inference/hypotheses_joint.csv).

[Training and matching](fit.py) · [Network implementation](network.py) · [Statistical inference](inference.py)
