# Replicating the study

In [Section 5](surface/README.md), we refit the models each trading day. In [Section 6](panel/README.md), each model is trained on the entire early part of the panel. Both tasks share data preparation and error measurement routines.

| File | Purpose |
|---|---|
| [data.py](data.py) | Check the calendar, sample, model inputs and maturity groups |
| [baselines.py](baselines.py) · [heston.py](heston.py) | Implement BS, AHBS, Carr–Wu and Heston |
| [network.py](network.py) | Initialize and standardize inputs, run forward and backward passes, and optimize with SCG |
| [metrics.py](metrics.py) | Measure IV and price errors, bid–ask coverage, convexity and monotonicity |
| [report.py](report.py) · [reference.py](reference.py) | Summarize the estimates and compare them with the paper |
| [inference.py](inference.py) · [joint.py](joint.py) | Run our paired MSE tests, bootstrap and joint Holm adjustments |
| [storage.py](storage.py) | Hash inputs and code, save checkpoints and resume estimation |
| [preflight.py](preflight.py) · [pricing_checks.py](pricing_checks.py) | Check gradients, pricing and isolation of the training sample |

For available settings, run `python -m replication surface --help` or `python -m replication panel --help`. The commands `python reproduce.py surface` and `python reproduce.py panel` use the full experimental specifications. Calling the module directly without model and depth lists runs a smaller set.

Each run stores its configuration in `settings.json`, daily error totals in `daily_sse.csv`, group metrics in `metrics.csv` and daily influence diagnostics and bootstrap results in `sensitivity.csv` where applicable. In `hypotheses.csv`, `primary=True` identifies the primary results. Use the [joint table](../results/inference/hypotheses_joint.csv) for the final Holm adjustment across both panel models.

[Results](../results/README.md) · [Methods and differences from the paper](../docs/METHODS.md)
