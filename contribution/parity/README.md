# Put–call parity check

**Can a hidden option price affect the training data?** In the main same-day exercise, the model sees only strikes divisible by 10. When we construct IV from the full chain, the call–put pair closest to spot can include a hidden strike. The dividend yield q implied by that pair then enters the IV calculation at other strikes.

[Sections 4 and 5.1 of the paper](https://pure.eur.nl/ws/files/146016267/Can_a_Machine_Correct_Option_Pricing_Models_.pdf#page=8) describe put–call parity and the strike split. The paper leaves open whether the authors recalculated q after the split. The audit below covers our implementation.

| Eligible strikes for parity | Training IVs affected by a test quote | AHBS + NN3 IVRMSE, pp |
|---|---:|---:|
| [Full chain](../../results/data/options_review.parity.json) | 283,768 of 743,524 | 0.165571 |
| [Training strikes only](../../results/data/options_train_parity.parity.json) | 0 of 743,524 | 0.166153 |

On the same 523,670 held-out contract observations across 878 sessions, IVRMSE rose by **0.351%**. Changing q affects both training and test IVs, so the comparison measures the sensitivity of the entire AHBS + NN3 procedure. We did not estimate the effect for other models. This overlap does not affect the one-session H1–H3 comparisons. H5 uses the second approach throughout.

- `python -m contribution.parity` checks the [daily totals](../../results/contribution/parity/daily.csv) and recomputes the [summary](../../results/summary/parity_summary.json) without raw quotes.
- `python reproduce.py parity` rebuilds the comparison after `surface` and `h5`. It uses the daily AHBS + NN3 forecasts before mixing, including the 503 early dates. It checks the hash of the held-out contract identifiers for each day.
- To fit the restricted version separately, run `python -m replication surface --models ahbs --depths 3 --split same --parity tens --output runs/strict_example`. Place both the standard and restricted parity panels in `panel_spx/`.

[Comparison code](__main__.py) · [Pair selection](../../data_tools/prepare_options.py)
