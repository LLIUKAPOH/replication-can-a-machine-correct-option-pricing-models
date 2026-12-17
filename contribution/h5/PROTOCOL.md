# H5 · Does varying the network weight improve IV interpolation?

We specified this experiment on December 17, 2026, before comparing the methods on the later sample. This is an exploratory extension of the replication. We had already seen results for related models on the same calendar. The 2016–2017 data suggested that linear interpolation was sensitive to the distance between neighboring strikes.

[Reproduction guide](README.md) · [Results](RESULTS.md)

## Information and comparisons

- Use SPX options with a midpoint above 0.125 and dividend yield q from put–call parity at strikes divisible by 10. Only quotes at these strikes are visible in each session. The other quotes are targets. Both component models and the feature calculations exclude the target’s price, IV, volume and spread. The sample is conditional on passing the initial quote filters.
- The first component reproduces AHBS + NN3. Fit it daily on visible quotes using seed 42 + YYYYMMDD, z-score standardization and up to 1,000 SCG steps.
- The second component linearly interpolates IV across strikes between the nearest visible neighbors on each side. Match the date, option type, expiration and AM/PM settlement. Compare all methods on the same targets with two neighbors. In the supplementary full-grid analysis, use the same AHBS + NN3 prediction for all four methods when either neighbor is missing.
- Choose the constant AHBS + NN3 weight w that minimizes the mixture’s MSE over [0, 1]. For the variable weight, use a network with one hidden layer of eight tanh units and a sigmoid output. The seven inputs are S/K, log time to expiration, the log of the gap between neighboring strikes divided by the current index level, position asymmetry, the average of the two log(1 + volume) values, the log of the mean relative spread of visible neighbors with a floor of 10⁻⁸, and log(1 + |N − L|), with N and L in IV percentage points. [Exact feature definitions](local.py).
- Estimate scaling parameters, fit the constant weight and train the weight network only on targets with both neighbors in 2016–2017. The daily component never trains on its own day’s targets. Fit the weight network once with seed 42. Divide its MSE by the training MSE of linear interpolation and apply an L2 penalty of 0.0001 to the weight matrices. Use L-BFGS-B with a 300-iteration limit. Keep the configuration, initialization and thresholds independent of test performance.
- Evaluate from January 2, 2018 through June 28, 2019. Freeze the weight network and refit the daily surface on visible strikes each day. The task is same-day interpolation. It does not forecast a future date.

## Decision rule

Compare the adaptive mixture with AHBS + NN3, linear interpolation and the constant-weight mixture. For each comparison, the null hypothesis is zero difference in MSE. Subtract the adaptive mixture’s MSE from the benchmark’s MSE. Each contract has equal weight. Use daily sums of loss differences and contract counts for a two-sided test with Newey–West standard errors, five lags and a 95% confidence interval. Apply Holm’s adjustment to the three p-values.

Full support for H5 requires three positive differences with Holm-adjusted p-values below 0.05. Check sensitivity at lags 10 and 21. Supplementary results cover IVRMSE, IVMAE, price errors, bid–ask coverage, monotonicity and convexity across strikes, gaps of 10, (10, 20] and above 20 points, and maturities of up to 60 days and over 60 days. These checks do not change the prespecified decision rule.
