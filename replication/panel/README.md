# Table 4 · Option panel

[Estimation and date selection](fit.py) · [BS](../../results/replication/panel_bs/metrics.csv) · [Heston](../../results/replication/panel_heston/metrics.csv) · [Joint H4 tests](../../results/inference/hypotheses_joint.csv)

Run `python reproduce.py panel` to fit BS and then Heston. Both use `options.parquet` and `daily_extended.parquet`. Our replication of Section 6 uses proxies for several daily series. [Sources and predictor construction](../../data/README.md).

| Sample | Period | Sessions | Quotes |
|---|---|---:|---:|
| Training | Jan 4, 2016 – Dec 29, 2017 | 503 | 604,749 |
| Evaluation | Jan 2, 2018 – Jun 28, 2019 | 375 | 662,445 |

NN3 uses S/K and time to expiration. NN3F adds VIX, LTV, an LTP estimate, realized volatility, EPU, revised ADS and changes in two yield spreads. Both Heston variants use a daily estimate of spot variance. Scaling parameters come from the training sample. The neural training objective gives each date the same total weight. Each quote on date t has weight 1/(T × nₜ).

For Panel A, select `period=test` and `unit=quote` in `metrics.csv`. Panel B compares four surface characteristics across all 878 sessions using `period=whole` and `unit=daily`. The `test_unflagged` and `test_ex_stress` rows evaluate the fitted models on additional subsamples.

H4 uses only the later dates for evaluation. Predictors reflect conditions on the quote date. Some use same-day option prices, and the ADS series includes revisions. The reported gain measures conditional surface accuracy given these inputs. The exercise does not test forecasts made by the previous session’s close.

The `importance.csv` file reports increases in IVRMSE when one input is set to zero on its original scale (`zero_raw`) or to its training mean (`zero_scaled`). Network parameters stay fixed. We [retrained networks without VIX](../../contribution/vix_pilot/README.md) only in the pilot.
