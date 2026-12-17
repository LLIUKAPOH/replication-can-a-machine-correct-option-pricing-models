# H5 · When do neighboring strikes help?

**H5 did not receive full support.** The adaptive mixture reduced IVRMSE by 62.26% relative to AHBS + NN3. Across the full sample with both neighbors, its gains over linear interpolation and the constant-weight mixture were statistically insignificant. H5 required the adaptive mixture to outperform all three benchmarks.

[Primary tests](../../results/contribution/h5/primary.csv) · [Errors by group](../../results/contribution/h5/metrics.csv) · [Subgroup analysis](../../results/contribution/h5/segments_exploratory.csv)

## Primary comparison

We interpolate European SPX options on the same trading day. The weight network trained on 237,188 targets with two neighbors across 503 sessions in 2016–2017. Evaluation covers 375 sessions from January 2, 2018 through June 28, 2019. Of 270,920 hidden quotes, 257,432 (95.02%) had two eligible visible neighbors. We compare all four methods on these same observations. IV is in percentage points.

| Method | IVRMSE | IVMAE | Price RMSE, index points | Price within bid–ask spread |
|---|---:|---:|---:|---:|
| AHBS + NN3 | 0.16799 | 0.10058 | 0.39935 | 66.71% |
| Linear interpolation | 0.06439 | 0.02128 | 0.12913 | 98.98% |
| Constant-weight mixture | 0.06537 | 0.02754 | 0.13388 | 98.85% |
| **Adaptive mixture** | **0.06339** | **0.02116** | **0.11110** | **99.22%** |

The null hypothesis for each pair is equal mean squared error. A positive ΔMSE favors the adaptive mixture. The interval for ΔMSE is in squared IV percentage points and carries no adjustment for multiple comparisons. The z-statistic uses daily totals of loss differences and Newey–West standard errors with five lags. We apply Holm’s adjustment to the three two-sided p-values.

| Benchmark | IVRMSE reduction | ΔMSE | 95% CI | z | p | Holm p | Days with lower error |
|---|---:|---:|---|---:|---:|---:|---:|
| AHBS + NN3 | 62.26% | 0.024202 | [0.007586, 0.040817] | 2.855 | 0.00431 | **0.01292** | 375/375 |
| Linear interpolation | 1.55% | 0.000128 | [−0.000617, 0.000872] | 0.336 | 0.73686 | 0.91776 | 295/375 |
| Constant weight | 3.03% | 0.000255 | [−0.000420, 0.000931] | 0.741 | 0.45888 | 0.91776 | 353/375 |

The accuracy of neighboring quotes explains much of the improvement over AHBS + NN3. The adaptive mixture assigns the daily network a mean weight of 3.54% and a median weight of 1.22%. Linear interpolation receives the remaining weight. The optimal constant network weight estimated on the early period is 15.90%.

Counting days with lower error ignores the size of losses. In the comparison with linear interpolation, February 5, 2018 and February 21, 2019 have a substantial influence on the mean effect. We retain both dates.

## Where the mixture improves on linear interpolation

This analysis is exploratory. The protocol specified the groups. We added subgroup significance tests after reviewing the aggregate results and adjusted for five comparisons. A positive gain means that the mixture reduced the error.

| Group | Quotes | Linear IVRMSE | Mixture IVRMSE | Gain | z | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Gap of 10 points | 146,816 | 0.05644 | 0.05867 | −3.95% | −1.043 | 0.8911 |
| Gap above 10 and up to 20 points | 29,381 | 0.03894 | 0.05027 | −29.12% | −0.926 | 0.8911 |
| **Gap above 20 points** | **81,235** | **0.08267** | **0.07483** | **9.48%** | **3.148** | **0.00657** |
| Maturity of 20–60 days | 177,760 | 0.06941 | 0.07119 | −2.57% | −0.509 | 0.8911 |
| **Maturity of 61–240 days** | **79,672** | **0.05146** | **0.04094** | **20.44%** | **5.255** | **0.000000739** |

The gap is the difference in index points between the two visible strikes. The mean network weight is 1.26% for a gap of 10 points and 7.82% for gaps above 20 points. The gap and maturity groups overlap, so the table cannot establish independent causal effects for these two variables. Statistical significance within one group alone does not establish a difference between groups.

## Robustness and limitations

- On the full grid of 270,920 targets, all methods use AHBS + NN3 for the 13,488 quotes without both neighbors. The mixture’s IVRMSE is 0.07859 versus 0.17080 for AHBS + NN3, a 53.99% reduction. Against linear interpolation with the same fallback, the gain is 0.97%.
- Using 10 or 21 lags preserves all three primary decisions. A block bootstrap with 1,999 replications gives a 95% interval of −0.00381 to 0.00663 percentage points for the IVRMSE reduction relative to linear interpolation.
- The first optimization reached its 300-iteration limit. Before inspecting the test errors, we continued optimization for 507 more iterations until convergence. IVRMSE was 0.06364. The Holm-adjusted p-value was 0.01272 against AHBS + NN3 and 1 against each of the other two benchmarks.
- Accurate individual quotes can still violate no-arbitrage conditions. On a comparable grid, prices violated convexity across strikes in 2.13% of cases for the adaptive mixture, 2.80% for linear interpolation and 0.013% for AHBS + NN3. The check uses neighboring triples with matching expiration, settlement convention and option type. Bid–ask coverage does not measure trading profitability.
- The daily component follows the project specification, with parity restricted to training strikes. We evaluate observed quotes that passed the price and volume filters. We hide quotes artificially, so the results apply to same-day IV reconstruction over this historical period.

## Reproducibility checks

In the [original run](../../results/contribution/h5/verification.json), the NN3 parameter hashes on three check dates matched a separate fit through the replication module. An independent SQL query verified daily interpolation errors on all 375 evaluation dates. The largest discrepancy in sums of squared errors was 1.14 × 10⁻¹³. We checked all three z-statistics and p-values using an explicit Bartlett weight matrix and a separate Holm calculation.

[Specification](PROTOCOL.md) · [Code and instructions](README.md)
