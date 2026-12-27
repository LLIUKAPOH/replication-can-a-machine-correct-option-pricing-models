# H5 · When does the distance between strikes matter?

**Our model extension.** We test whether choosing a separate neural network weight for each held-out quote improves same-day implied volatility (IV) estimates when we combine the network with linear interpolation.

[Protocol](PROTOCOL.md) · [Findings and limitations](RESULTS.md) · [Primary tests](../../results/contribution/h5/primary.csv) · [All tables](../../results/contribution/h5/)

## Intuition and scope

Suppose we want to estimate IV for a call with strike 105. If the closest visible calls with the same expiration and settlement convention have strikes 100 and 110, linear interpolation gives the average of their IVs. When neighboring strikes are farther apart, information from the full surface may be more useful.

* **N** is the daily AHBS + NN3 estimate from the [replication](../../replication/). We fit the quadratic model and the three-hidden-layer network each day using visible strikes.
* **L** is the linear interpolation of IV between the closest visible strikes on the left and right. When either side is missing, all methods use N in the full-grid analysis. The primary comparison requires both neighbors.
* **L + w(N − L)** is our mixture. One version uses a single weight. The other uses a network with 73 parameters to estimate a weight between 0 and 1 from seven features. These include the gap between strikes, liquidity at neighboring strikes and disagreement between the forecasts. The network learns the weight without a fixed distance threshold or a monotonicity constraint.

We split the strikes each day. Only strikes divisible by 10 are visible. The call–put pairs used to estimate dividend yields come from this same subset. After the initial filters, the hidden quote’s price, IV, spread and volume are excluded from the features. We also split the dates to train and evaluate the mixture weights.

| Stage | Sessions | Hidden quotes | With both neighbors |
|---|---:|---:|---:|
| Train weights, Jan 4, 2016 – Dec 29, 2017 | 503 | 252,750 | 237,188 |
| Evaluate with the weight network frozen, Jan 2, 2018 – Jun 28, 2019 | 375 | 270,920 | 257,432 |

## Run from the project root

To check the statistics alone, run `python -m verification`. The command uses the saved aggregates and the Python standard library. Look for the three H5 rows in the table of nine comparisons.

After [installing the dependencies](../../docs/REPRODUCE.md#install-dependencies-and-run-the-tests), test feature construction, sample splits, network gradients, the Holm adjustment and missing observations. Without the private panel, ten tests run and three integration tests are skipped.

```bash
python -m unittest -v contribution.h5.test_daily contribution.h5.test_gate contribution.h5.test_evaluate
```

The full H5 run needs only `panel_spx/options_train_parity.parquet`. If the file is missing, prepare the [input exports](../../data/README.md) and run `python -m data_tools.build --stage options`. H5 can run independently of the replication models.

```bash
python -m contribution.h5 --workers 2
```

This command is equivalent to `python reproduce.py h5 --workers 2`. It runs every step on one machine. Set `--workers` to a value from 1 to 4 for parallel daily fits. After an interruption, repeat the same command to resume from verified checkpoints.

* **Reference tables** stay unchanged in `results/contribution/h5/`.
* **New results** appear in `runs/contribution/h5/`. Start with `primary.csv` and then open `verification.json`.
* **Private quote-level predictions** stay in `runs/private/h5/`. The files `slot3.zip`, `slot4.zip` and `slot5.zip` divide the 878 dates into three disjoint groups. Keep them for the parity check. Do not publish this folder.

Before estimation, the program checks the calendar, contracts, parity strikes, bids, asks and volumes. The check is independent of row order and Parquet compression. Each new run records SHA-256 hashes of the actual input file and source code, along with library versions. Keep checkpoints from different runs separate. When changing the configuration, archive both previous output folders under `runs/`. WRDS data vintages with revised quotes may fail the sample check.

## Computation order

| Module | Purpose |
|---|---|
| [`__main__.py`](__main__.py) | Stage order and number of workers |
| [daily.py](daily.py), [batch.py](batch.py) | Trading calendar, strike split and AHBS + NN3 predictions |
| [local.py](local.py) | Neighbor selection, features and mixture formula |
| [gate.py](gate.py), [fit.py](fit.py) | Estimate the constant weight and train the network on the early period |
| [convergence.py](convergence.py) | Continue optimization to check convergence |
| [evaluate.py](evaluate.py) | Errors and three primary comparisons on the later period |
| [verify.py](verify.py) | Cross-check NN3, verify interpolation in SQL, recompute statistics independently and analyze subgroups |

## Reading the tables

In the [metrics table](../../results/contribution/h5/metrics.csv), `sample` distinguishes quotes with both neighbors (`paired`), the full grid (`all`) and quotes missing a neighbor (`no_pair`). The model names `ahbs_nn3`, `linear`, `fixed`, `adaptive` and `continued` refer to the daily model, linear interpolation, the constant-weight mixture, the primary adaptive mixture and the adaptive mixture after further optimization.

In the [primary tests](../../results/contribution/h5/primary.csv), `reduction_pct_of_baseline` is the percentage reduction in IVRMSE. Two-sided p-values refer to the difference in MSE. Full support for H5 requires three positive differences with `holm_p < 0.05`. [Maturity and strike-gap subgroups](../../results/contribution/h5/segments_exploratory.csv) are supplementary and do not change the primary decision rule.

In new runs, `daily.csv` contains daily error totals, `weights.csv` reports the weight distribution, and `tests.csv` and `robustness.csv` contain sensitivity checks. The files `gate.json` and `gate_continued.json` store weights and optimizer settings. Hashes in the reference files describe the original run before the modules were reorganized. Allow for BLAS and platform differences when comparing new estimates.
