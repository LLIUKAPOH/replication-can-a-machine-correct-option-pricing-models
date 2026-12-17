# Independent verification of the results

Run these commands from the project root. The verification uses the Python standard library and saved daily error totals. It runs offline without fitting any models.

```bash
python -m verification
python -m unittest discover -s verification -v
```

The first command reads aggregates from `results/`, repeats the calculations and saves a report in `runs/verified/`. The second tests the verification algorithm, including an independent calculation of the variance using a double sum. After a full refit on your own data, use the same procedure to check the new results.

```bash
python -m verification --source runs --output runs/verified_refit
```

The source directory must follow the layout of `results/`. The checks expect the full specification, trading calendar and sample sizes of this replication. Using another sample requires a separate justification for changing these reference values. Incomplete data, mismatched identifiers or differences between the saved and recomputed values cause a nonzero exit code. A report from a previous run may still be on disk after a failed check.

## Reading the report

| Output file | Contents |
|---|---|
| `primary_verified.csv` | Nine paired comparisons, each from the benchmark to the alternative. Each row reports both IVRMSE estimates, relative reduction, MSE difference, standard error, 95% interval, z-statistic, p-value and Holm adjustments. |
| `paper_cells.csv` | 280 comparisons for Tables 2–4. `paper_pp` is the published estimate in IV percentage points, `rmse_pp` is our estimate and `difference_pp` is our estimate minus the published value. |
| `paper_gaps.csv` | Mean, median and maximum absolute differences, plus counts of cells within 0.05 and 0.10 percentage points of the paper. Each `horizon=all` row summarizes a full table. |
| `checks.json` | Scope of verification and the H5 decision. Full support for H5 requires three significant gains for the adaptive mixture. |

**A positive MSE difference favors the alternative.** In [inference.py](inference.py), the numerator sums the differences between daily sums of squared errors (SSE). The denominator counts all quotes. To calculate each day’s contribution to the variance, subtract the estimated MSE difference times that day’s quote count from its SSE difference. Rolling sums over six sessions with zero padding at the boundaries give the Newey–West estimator with five lags and Bartlett weights. Two-sided p-values use the standard normal distribution. The intervals for ΔMSE are pointwise and expressed in squared IV percentage points.

The `holm_p` adjustment applies within each of three families. Four H1–H3 tests evaluate one-session surface transfer, two H4 tests evaluate conditional panel estimates, and three H5 tests evaluate the adaptive mixture at strikes with two neighbors. The field `holm_all_six_p` combines the first two families. H4 uses the [joint table](../results/inference/hypotheses_joint.csv) with both models. H5 uses the [three primary comparisons](../results/contribution/h5/primary.csv).

## Scope and limitations

- [samples.py](samples.py) checks the 878 dates, offsets of 1, 5 and 21 sessions, observation counts and stored hashes of contract identifiers and target IVs across models. H4 uses only the 375 later sessions for evaluation. The original same-day test and H5 must contain the same contracts. Their IVs may differ because H5 estimates parity using training strikes only.
- [tables.py](tables.py) recomputes pooled IVRMSE and IVMAE from daily totals. It uses paired observations and estimates for the surface characteristics in Table 4B across all 878 dates. For the subgroups in Tables 3 and 4A, only aggregate moments are available. The checks verify that each partition by maturity or moneyness reproduces the overall errors and observation counts. A checksum covers the values transcribed from the [published tables](../replication/reference.py) and their cell labels.
- Matching hashes across models cannot establish the accuracy of individual source quotes. Independently verifying quote selection, training and contract-level predictions requires the [source data](../data/README.md). H5 subgroup results fall outside the nine primary comparisons.
