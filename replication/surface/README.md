# Tables 2–3 · Daily IV surfaces

[Daily estimation](fit.py) · [Calibration diagnostics](diagnostics.py) · [BS and AHBS](../../results/replication/depth/metrics.csv) · [Carr–Wu and Heston](../../results/replication/structural_depth/metrics.csv)

After building `options.parquet`, run `python reproduce.py surface --workers 2` from the project root. For each baseline, we compare its predictions with five neural variants, NN1–NN5.

| Horizon in sessions | Training observations | Evaluation sample |
|---|---|---|
| 0 | Strikes divisible by 10 | Remaining strikes on the same day. 878 sessions, 523,670 quotes |
| 1 | All eligible quotes on day t | One session later. 877 sessions, 1,265,938 quotes |
| 5 | Same fit from day t | Five sessions later. 873 sessions, 1,261,148 quotes |
| 21 | Same fit from day t | Twenty-one sessions later. 857 sessions, 1,242,400 quotes |

For horizons 1, 5 and 21, the parameters stay fixed at their training-date values. We evaluate each surface at the observed S/K ratios and maturities on the target date. Heston also uses the target date’s interest rates and dividend yields. A [separate experiment](../../contribution/persistence/README.md) forecasts IV for the same contract using information available on the initial date.

At horizon 0, the standard dividend yield calculation can use a hidden quote. Our [training-strike parity check](../../contribution/parity/README.md) measures the effect for AHBS + NN3. The primary H1–H3 comparisons use only horizon 1.

Table 2 covers 4 horizons × 4 models × 6 variants. Table 3 covers 2 horizons × 4 models × 2 variants × 7 groups. To repeat either set of model fits in a fresh directory, run one of the following commands.

```bash
python -m replication surface --models bs ahbs --depths 1 2 3 4 5 --workers 2 --output runs/example_bs_ahbs
python -m replication surface --models cw heston --depths 1 2 3 4 5 --workers 2 --output runs/example_cw_heston
```

These manual commands use separate directories for inspecting individual specifications. Use `python reproduce.py surface` to produce the standard inputs for joint inference.
