<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/volatility-surface.svg#still">
  <img src="docs/assets/volatility-surface.svg" alt="Can a Machine Correct Option Pricing Models?">
</picture>

# SPX option pricing

[Results](results/README.md) · [Methods](docs/METHODS.md) · [Data](data/README.md) · [Reproduce](docs/REPRODUCE.md)

A neural correction cut the next-session error of a quadratic volatility surface by **39.46%**. A network trained directly on implied volatility (IV) achieved nearly the same accuracy without the pricing model.

We replicate Tables 1–4 of [Almeida, Fan, Freire & Tang (2023)](https://doi.org/10.1080/07350015.2022.2099871) using **1,267,194 SPX option quotes** from 878 sessions between January 2016 and June 2019. Our extension tests whether a learned blend of models can beat linear interpolation between neighboring strikes.

## Verify the results

Run this from the repository root with Python 3.12. The check works offline with the standard library.

```bash
python3 reproduce.py
```

Look for `Verified 280 cells and 9 primary comparisons`. The [verification code](verification/README.md) recomputes statistics from daily error totals and writes to `runs/verified/`. [Refitting the models](docs/REPRODUCE.md#rebuild-the-data-and-refit-the-models) requires licensed OptionMetrics data from WRDS.

## What does the network learn?

Each day, the ad hoc Black–Scholes model (AHBS) fits IV as a quadratic function of the index-to-strike ratio (S/K) and time to expiry. A [neural network with three hidden layers (NN3)](replication/network.py) learns the difference between observed and fitted IV. We [add its prediction](replication/surface/fit.py) to the AHBS estimate.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/neural-correction.svg#still">
  <img src="docs/assets/neural-correction.svg" alt="S/K and maturity feed AHBS and a network with 32, 16 and 8 hidden units. The corrected IV is the sum of AHBS and the predicted residual.">
</picture>

### Does the benchmark matter?

A positive gain means **AHBS + NN3** reduced the root mean squared error of IV relative to the benchmark. We [adjust p-values](docs/METHODS.md#statistical-protocol) within each family of tests.

| Benchmark | Gain | Holm p |
|:---|---:|---:|
| [AHBS alone](results/summary/primary_verified.csv) | **39.46%** | < 0.001 |
| [Direct NN3](results/summary/primary_verified.csv) | −0.13% | 0.1535 |
| [Yesterday’s IV](contribution/persistence/README.md) | 1.60% | 0.1199 |

**Surface transfer.** The first two tests use 1,265,938 quotes. We freeze each fitted surface and evaluate it at the next session’s observed S/K and maturity. The correction beat AHBS alone. We found no significant advantage over the direct network.

**Contract forecast.** In a separate test, we match contracts across consecutive sessions. For each of the 875,333 pairs, we use the initial spot price and the known remaining maturity. The small gain over yesterday’s IV was statistically insignificant.

## Can neighboring strikes fill a missing quote?

In [our extension (H5)](contribution/h5/README.md), we hide selected strikes and estimate their IV on the same day. A second network learns how to blend the corrected surface with linear interpolation between the nearest visible strikes. We compare four methods on the **257,432 hidden quotes** with neighbors on both sides.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/interpolation.svg#still">
  <img src="docs/assets/interpolation.svg" alt="IV error in percentage points. AHBS + NN3 scored 0.16799, linear interpolation 0.06439, a fixed mixture 0.06537 and the adaptive mixture 0.06339. Lower is better.">
</picture>

The adaptive mixture reduced error by **62.26%** against AHBS + NN3. Its gains over linear interpolation (1.55%) and a fixed mixture (3.03%) were statistically insignificant. H5 required a significant gain in [all three comparisons](results/contribution/h5/primary.csv), so the evidence falls short.

The mixture gave the corrected surface just [3.54% of the weight](results/contribution/h5/weights.csv) on average. When neighboring strikes were more than 20 index points apart, the mixture reduced error by 9.48% relative to interpolation. This [subgroup finding](contribution/h5/RESULTS.md) is exploratory.

## How close is the replication?

**229 of 280 estimates** fall within 0.10 percentage points of the [published values](results/summary/paper_cells.csv). The largest gap is the Black–Scholes skew error in Table 4B. We obtain 7.77 percentage points and the paper reports 13.35.

| Experiment | Results |
|:---|:---|
| [Sample selection](data_tools/prepare_options.py) | [Table 1 counts](results/data/table1_counts.csv) |
| [Daily surfaces](replication/surface/README.md) | [Tables 2–3](results/summary/paper_gaps.csv) |
| [Panel models](replication/panel/README.md) | [Joint tests](results/inference/hypotheses_joint.csv) |
| [Put–call parity](contribution/parity/README.md) | [Leakage check](results/summary/parity_summary.json) |
| [VIX sensitivity](contribution/vix_pilot/README.md) | [33-day pilot](results/contribution/vix_pilot/metrics.csv) |

The panel in Table 4 uses same-day inputs and revised macroeconomic data. Those inputs [limit what we can conclude](docs/METHODS.md#differences-from-the-paper) about real-time forecasts.

---

**Team 2 · Research Seminar 3** · [Replication code](replication/README.md) · [Team contributions](contribution/README.md)

## License

The project’s original code is available under the [MIT License](LICENSE). The MIT grant excludes research reports and market data. OptionMetrics data remain subject to the provider’s terms.
