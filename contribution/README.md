# Team 2’s contributions

| Research question | Experiment | Scope |
|---|---|---|
| Can we choose the interpolation weight based on the quality of neighboring quotes? | [H5. Adaptive mixture](h5/README.md) | Our main model extension, three paired tests and exploratory subgroup analysis |
| Can a hidden quote affect training IVs through the dividend yield? | [Put–call parity](parity/README.md) | Two parity estimates for AHBS + NN3 over 878 trading dates |
| How well does yesterday’s IV predict the IV of the same option? | [Matched-contract forecasts](persistence/README.md) | Supplementary check under three configurations |
| What changes when we train a network without VIX? | [VIX pilot](vix_pilot/README.md) | Exploratory experiment with 33 evaluation dates |

We also specified six comparisons for H1–H4 and added [paired statistical tests](../replication/inference.py). The [summary table](../results/summary/primary_verified.csv) assigns the six replication comparisons and three H5 comparisons to their respective test families. The [independent verification](../verification/README.md) uses saved error totals and requires no WRDS access.
