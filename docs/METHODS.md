# Replication specification and limitations

Almeida, C., Fan, J., Freire, G. and Tang, F. (2023). [Can a Machine Correct Option Pricing Models?](https://doi.org/10.1080/07350015.2022.2099871) Journal of Business & Economic Statistics, 41(4). The paper first appeared online in 2022. Section numbers below refer to the [journal version](https://pure.eur.nl/ws/files/146016267/Can_a_Machine_Correct_Option_Pricing_Models_.pdf).

## Scope of the replication

| Source | Our implementation | Coverage |
|---|---|---|
| Section 4, Table 1 | Invert bid–ask midpoints to obtain IV, 5 S/K groups × 2 maturity groups | [10 groups](../results/data/table1_counts.csv) |
| Section 5, Table 2 | BS, AHBS, Carr–Wu and Heston, each as a baseline and with NN1–NN5 | 96 IVRMSE estimates |
| Section 5, Table 3 | Errors by five S/K groups and two maturity ranges | 112 IVRMSE estimates |
| Section 6, Table 4A | BS and Heston, each as a baseline and with NN3 and NN3F on the later dates | 48 IVRMSE estimates |
| Section 6, Table 4B | Level, term structure, skew and skew term structure over all 878 dates | 24 RMSE estimates |
| Section 6, Figure 2 | Increase in IVRMSE when each NN3F input is set to zero in turn | [BS](../results/replication/panel_bs/importance.csv) and [Heston](../results/replication/panel_heston/importance.csv) |

We transcribed the published benchmarks into [reference.py](../replication/reference.py) for reporting. We reproduce selected results from the paper. Our team designed the additional statistical tests for H1–H4, the H5 experiment and the robustness checks.

## Models and units

The daily neural network takes two inputs, the index-to-strike ratio m = S/K and time to expiration τ in years. The BS baseline gives a constant IV. AHBS uses ordinary least squares with regressors 1, m, m², τ, τ² and mτ. For Carr–Wu, we select the positive root of the quadratic equation in variance. We recover IV from Heston prices by numerical inversion.

For a baseline B, the network approximates the residual IV − B. The final estimate is B + NN. With a constant BS baseline in the daily experiment, centering the target makes this equivalent to training directly on IV. The `bs_nn3` column therefore represents the direct network. See [surface/fit.py](../replication/surface/fit.py).

| Network | Hidden layers | Inputs | Parameters |
|---|---|---:|---:|
| NN1 | 32 | 2 | 129 |
| NN2 | 32, 16 | 2 | 641 |
| NN3 | 32, 16, 8 | 2 | 769 |
| NN4 | 32, 16, 8, 4 | 2 | 801 |
| NN5 | 32, 16, 8, 4, 2 | 2 | 809 |
| NN3F | 32, 16, 8 | 10 | 1,025 |

The hidden layers use logistic activations and the output is linear. We estimate input and target scaling on training observations. Weights use Glorot uniform initialization and biases start at zero. Daily fits use seed 42 + YYYYMMDD, while panel fits use seed 42. The primary runs disable internal validation and use all training observations.

The paper reports scaled conjugate gradient optimization in MATLAB. Our [SCG implementation](../replication/network.py) uses up to 1,000 iterations, a gradient norm threshold of 10⁻⁶, initial σ = 5 × 10⁻⁵ and λ = 5 × 10⁻⁷. The authors’ exact initialization, input preprocessing, internal validation settings and MATLAB version are unknown. Our implementation follows [Møller’s algorithm](https://doi.org/10.1016/S0893-6080(05)80056-5). Our damping and step acceptance rules can affect the optimization path. Comparing depths also changes the parameter count.

## Numerical checks

- [Heston](../replication/heston.py) uses the [COS method](https://ir.cwi.nl/pub/13283/13283D.pdf) with 1,024 initial modes. The grid doubles at problematic points up to 16,384 modes. The daily calibration estimates current variance. The panel takes it as a separate input. We fit parameters to IV errors without imposing the Feller condition. The [independent checks](../replication/pricing_checks.py) use a numerical solution to the Riccati equations, an integral pricing formula and Brent’s method for inversion.
- [Carr–Wu](../replication/baselines.py) required 166 objective function evaluations on June 23, 2016. A retry with a limit of 300 is allowed only for the same failure on that date. The [exception log](../results/replication/structural_depth/exceptions.json) and [calibration records](../results/replication/structural_depth/calibrations.csv) document the run. The decision to retry is independent of the test error.
- IV errors are in percentage points and option price errors in index points. Nonpositive predicted IVs remain in the IV error calculation but cannot be used to recover a price. Monotonicity and convexity checks detect local violations across strikes. Bid–ask coverage does not measure trading profitability.

## Statistical protocol

For each pair of methods A and B, we test the null hypothesis of equal mean squared error. Let nₜ be the number of quotes on date t and SSE the sum of squared errors. We estimate the effect as Σₜ(SSEₐ,ₜ − SSEᵦ,ₜ) / Σₜ nₜ. A positive difference favors B. We compute IVRMSE as √(total SSE / total quote count).

We sum errors within each session to account for common market shocks. Newey–West standard errors use Bartlett weights and five lags. Tests are two-sided at the 5% level. The confidence intervals for ΔMSE are pointwise, without adjustment for multiplicity. Robustness checks use 10 and 21 lags, a stationary bootstrap with 1,999 replications and a mean block length of 10 days, and exclusions of stress dates.

We adjust p-values using Holm’s method within three families of tests. These comprise four next-session comparisons, two panel comparisons and three H5 comparisons. The `holm_all_six_p` column combines the first two families. Full support for H5 requires the mixture to beat all three benchmarks. The [H5 protocol](../contribution/h5/PROTOCOL.md) records the prespecified rule and our prior experience with this calendar. We added subgroup significance tests after seeing the primary results.

## Differences from the paper

1. We use WRDS closing SPX levels in place of Bloomberg. We selected the strict midpoint cutoff of more than 1/8 after comparing counts with Table 1. Our sample includes three more observations than the published sample.
2. In the same-day replication, we estimate dividend yields from the full option chain. A hidden strike can enter the parity calculation. A [second calculation](../contribution/parity/README.md) measures the effect of excluding those quotes for AHBS + NN3.
3. The panel uses proxies for LTV, LTP, realized variance and spot variance. The [data guide](../data/README.md) details the sources, substitutions and input requirements. Contemporaneous market predictors and revised ADS data limit conclusions about the information available in real time.
4. We estimate the [Table 4B characteristics](../replication/metrics.py) using group means of IV and differences between those means. The largest discrepancy concerns BS skew. Constant BS implies zero skew, so this error depends directly on the measurement of observed skew. The reason for the difference from the published figure remains unresolved.
