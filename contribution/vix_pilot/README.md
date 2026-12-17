# Excluding VIX · BS pilot

We retrain each network with its own set of inputs. The command `python reproduce.py vix` selects 33 training dates and 33 evaluation dates, evenly spaced over their respective calendars. The test sample contains 58,079 quotes. All networks receive S/K and time to expiration.

| Predictors beyond the option coordinates | Model | IVRMSE, pp |
|---|---|---:|
| None | `bs_nn3` | 4.422 |
| Eight daily predictors | `bs_nn3f` | 4.127 |
| Seven predictors excluding VIX | `bs_no_vix` | 3.569 |
| VIX | `bs_vix` | 1.995 |
| VIX, EPU and changes in both spreads | `bs_reduced` | 1.927 |

These findings apply only to the smaller pilot sample. The [full H4 experiment](../../replication/panel/README.md) compares only the first two sets of inputs. It cannot isolate the contribution of VIX.

[Input selection and refitting](../../replication/panel/fit.py) · [Settings](../../results/contribution/vix_pilot/settings.json) · [All metrics](../../results/contribution/vix_pilot/metrics.csv)
