# Results · Team 2

**The most consistent finding** is that the neural correction reduced AHBS error by 39.46% on the next trading session. A simpler network that predicts IV directly achieved similar accuracy on the same options. In H5, our adaptive mixture outperformed AHBS + NN3. Its gains over linear interpolation and the constant-weight mixture were statistically insignificant.

[All nine comparisons and confidence intervals](summary/primary_verified.csv) · [280 estimates alongside the paper](summary/paper_cells.csv) · [Differences by table](summary/paper_gaps.csv)

## Model comparisons

Each row compares the first method with the second. IVRMSE is in volatility percentage points. A positive reduction means the second method has lower IVRMSE. The tests assess equality of mean squared error. The last column gives two-sided p-values after Holm adjustment within each family.

| Test | Comparison | IVRMSE before → after | Reduction | z | Holm p |
|---|---|---:|---:|---:|---:|
| H1 | AHBS → AHBS + NN3 | 1.93707 → 1.17271 | 39.46% | 28.706 | < 0.001 |
| H2 | Direct NN3 → AHBS + NN3 | 1.17122 → 1.17271 | −0.13% | −1.770 | 0.1535 |
| H3a | AHBS + NN1 → AHBS + NN3 | 1.17401 → 1.17271 | 0.11% | 1.349 | 0.1774 |
| H3b | AHBS + NN5 → AHBS + NN3 | 1.18147 → 1.17271 | 0.74% | 8.582 | < 0.001 |
| H4 BS | NN3 → NN3F | 3.81902 → 1.27289 | 66.67% | 4.672 | < 0.001 |
| H4 Heston | NN3 → NN3F | 1.79341 → 1.57572 | 12.14% | 1.997 | 0.0458 |
| H5 | AHBS + NN3 → adaptive mixture | 0.16799 → 0.06339 | 62.26% | 2.855 | 0.0129 |
| H5 | Interpolation → adaptive mixture | 0.06439 → 0.06339 | 1.55% | 0.336 | 0.9178 |
| H5 | Constant-weight mixture → adaptive mixture | 0.06537 → 0.06339 | 3.03% | 0.741 | 0.9178 |

- **H1–H3.** The sample covers 877 sessions and 1,265,938 quotes. We cannot conclude that three layers beat both one and five layers. The gain over five layers is statistically significant but amounts to just 0.00876 percentage points.
- **H4.** The test sample covers 375 sessions and 662,445 quotes. The Heston result is borderline. Adjusting jointly for all six comparisons gives p = 0.1374. Use the [joint results](inference/hypotheses_joint.csv) when reading the CSV files. Each panel’s individual folder temporarily assigns p = 1 to the missing second model.
- **H5.** The primary sample contains 257,432 hidden quotes with neighbors on both sides across 375 sessions. The mixture met one of the three criteria. In the [exploratory analysis](contribution/h5/segments_exploratory.csv), the mixture reduced error by 9.48% relative to interpolation when neighboring strikes were more than 20 points apart, with Holm-adjusted p = 0.00657. Significance within one group alone does not establish a difference between groups.

## Agreement with the paper

| Table | What we compared | Matching counts or IV difference ≤ 0.10 pp |
|---|---|---:|
| [1](data/table1_counts.csv) | Observations by group | 9 of 10 groups |
| 2 | Models and horizons | 88 of 96 cells |
| 3 | Strikes and maturities | 105 of 112 cells |
| 4 | Panel and surface characteristics | 36 of 72 cells |

The largest discrepancy is the BS skew error in Table 4B. Our estimate is 7.77 percentage points and the paper reports 13.35. H4 tests errors for individual IVs in Panel A. [Methods and limitations](../docs/METHODS.md).

## Files

The `replication/` and `contribution/` directories contain aggregates from the original runs. To regenerate the files in `summary/`, run `python reproduce.py` from the project root. The verification command writes its output to `runs/verified/`. The `settings.json` files and other logs preserve source filenames and checksums from the original runs. Paths in these logs refer to the directory structure before the code was reorganized.

[Run the project](../README.md) · [Parity](../contribution/parity/README.md) · [Matched-contract forecasts](../contribution/persistence/README.md) · [VIX pilot](../contribution/vix_pilot/README.md)
