# Can a Machine Correct Option Pricing Models?

**Team 2 · Research Seminar 3 · SPX, January 2016 – June 2019**

We reproduce the calculations behind Tables 1–4 in [Almeida, Fan, Freire and Tang (JBES, 2023)](https://doi.org/10.1080/07350015.2022.2099871). We also test when a neural network and interpolation between neighboring strikes work better together for estimating implied volatility (IV).

[Main findings](results/README.md) · [Comparison with the paper](results/summary/paper_cells.csv) · [Our H5 model](contribution/h5/README.md) · [Data sources](data/README.md) · [Methods and limitations](docs/METHODS.md)

## 1. Verify the results without WRDS

Open a terminal in the project root, the directory containing `reproduce.py`. In the ZIP distribution this directory is called `Team2_SPX`. This step uses only the Python 3.12 standard library. It requires no package installation or data downloads.

```bash
python3 reproduce.py
```

On Windows, you can use `py -3.12` in place of `python3`. The command checks that the models in each comparison use the same observations, recomputes statistics from daily error totals and writes a report to `runs/verified/`. It leaves the original files in `results/` unchanged. Expect nine primary comparisons and a check of 280 cells from Tables 2–4. [Scope of verification](verification/README.md).

| Research question | Code and methods | Results |
|---|---|---|
| How do we select options and recover IV? | [Panel construction](data_tools/prepare_options.py) | [Table 1](results/data/table1_counts.csv) |
| How well does a surface transfer across 1, 5 and 21 trading sessions? | [Section 5 replication](replication/surface/README.md) | [Tables 2 and 3](results/summary/paper_cells.csv) |
| What do eight daily predictors add? | [Section 6 replication](replication/panel/README.md) | [BS](results/replication/panel_bs/metrics.csv) · [Heston](results/replication/panel_heston/metrics.csv) |
| How do we test H1–H4? | [Paired tests](replication/inference.py) · [Holm adjustment](replication/joint.py) | [Six comparisons](results/inference/hypotheses_joint.csv) |
| When does an adaptive mixture help? | [Our H5 experiment](contribution/h5/README.md) | [Three comparisons](results/contribution/h5/primary.csv) · [Subgroups](results/contribution/h5/segments_exploratory.csv) |
| How much does using hidden quotes to estimate dividend yields matter? | [Put–call parity check](contribution/parity/README.md) | [Both estimates](results/summary/parity_summary.json) |
| Can we beat yesterday’s IV for the same contract? | [Matched contracts](contribution/persistence/README.md) | [Three scenarios](results/contribution/persistence/robustness.csv) |
| What changes when we exclude VIX? | [Pilot with 33 test dates](contribution/vix_pilot/README.md) | [Model comparison](results/contribution/vix_pilot/metrics.csv) |

## 2. Install dependencies and run the tests

The model code requires additional packages. The main runs used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and DuckDB 2.0.1 on CPUs. On macOS or Linux, run these commands from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

In Windows PowerShell, replace the first two lines with `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. The suite skips three H5 integration tests if the licensed panel is unavailable. The other tests use synthetic data and saved aggregates.

## 3. Rebuild the data and refit the models

The [data guide](data/README.md) lists the sources, date ranges, filenames and required fields. The distribution excludes WRDS quotes, raw external series and individual contract forecasts. The first build of the daily predictors requires a base R installation with `Rscript` to extract the data in `rv5.rda`.

For **H5 and Tables 1–3**, place three files in `data/raw/` — `quotes.gz`, `index.gz` and `DTB3.csv`. You can then build the option panels, run a short test and reproduce H5 independently.

```bash
python -m data_tools.build --stage options
python reproduce.py pilot
python reproduce.py h5 --workers 2
```

For **all experiments**, also supply the files in `data/sources/`. The first command checks input availability. The second builds any missing panels. The third runs the full estimation and verification.

```bash
python -m data_tools.build --stage all --check
python -m data_tools.build --stage all
python reproduce.py all --workers 2
```

A full run on one machine can take many hours. The `pilot` command uses three dates and ten optimization steps. Its estimates are excluded from the research results.

### Run individual stages

| Command | Task | Output |
|---|---|---|
| `python reproduce.py surface` | Four daily models with one to five hidden layers | `runs/replication/depth/` and `runs/replication/structural_depth/` |
| `python reproduce.py panel` | BS and Heston with NN3 and NN3F | `runs/replication/panel_bs/` and `runs/replication/panel_heston/` |
| `python reproduce.py joint` | Combine the main tests after `surface` and `panel` | `runs/inference/` |
| `python reproduce.py h5` | Fit daily models, learn mixture weights, evaluate and analyze subgroups | `runs/contribution/h5/` |
| `python reproduce.py parity` | Compare two parity estimates after `surface` and `h5` | `runs/contribution/parity/` |
| `python reproduce.py persistence` | Forecast IV for matched contracts | `runs/contribution/persistence/` |
| `python reproduce.py vix` | Refit the pilot models with different predictor sets | `runs/contribution/vix_pilot/` |

Set `--workers` to a value from 1 to 4 to run daily fits in parallel. Each panel model estimates common parameters across dates, so this setting has no effect on panel training. The full run saves its verification report to `runs/verified_refit/`. To repeat the check, run `python -m verification --source runs --output runs/verified_refit`.

If `surface`, `panel` or `h5` stops early, repeat the same command. The code reuses compatible checkpoints and restarts any unfinished network from the beginning. When changing the data or specification, save previous panels and runs separately and use a fresh copy of the project. Keep `data/raw/`, `data/sources/`, `panel_spx/` and `runs/` private.

## 4. Interpret the findings

- The correction reduced AHBS IVRMSE by **39.46%** when transferring the surface to the next session. We found no statistically significant advantage over a network that predicts IV directly.
- H4 evaluates surfaces on new dates using same-day predictors. Some predictors come from option quotes, and the ADS series includes revisions. These features limit what we can infer about real-time forecasting.
- In H5, the adaptive mixture reduced IVRMSE by **62.26%** relative to AHBS + NN3. Across the full paired sample, the gains over linear interpolation and a constant-weight mixture were statistically insignificant. In an exploratory subgroup with gaps above 20 index points between neighboring strikes, the mixture reduced IVRMSE by **9.48%** relative to interpolation.

The saved settings describe the code and environment of the original runs before the project was reorganized into modules. BLAS implementations, floating-point arithmetic and revisions to the input series can affect new fits. Use step 1 to check the exact findings reported here.
