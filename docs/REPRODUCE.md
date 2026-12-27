# Reproducing the SPX study

[Overview](../README.md) · [Input files](../data/README.md) · [Verification methods](../verification/README.md) · [Results](../results/README.md)

Run all commands from the repository root, next to [reproduce.py](../reproduce.py).

## Check saved results offline

With Python 3.12, this route uses only the standard library. No WRDS account or packages are required.

```bash
python3 reproduce.py
python3 -m unittest discover -s verification -v
```

On Windows use `py -3.12` in place of `python3`. The first command reads [saved aggregates](../results/) and writes to `runs/verified/`. It checks the samples, recomputes the nine primary comparisons and compares 280 estimates with the paper. It also checks Table 1, parity, the matched-contract forecasts and the VIX pilot. The second command tests the verification code.

The report includes [primary_verified.csv](../results/summary/primary_verified.csv), [paper_cells.csv](../results/summary/paper_cells.csv) and [checks.json](../results/summary/checks.json). Check the command’s exit status before using the output. A failed run may leave an older report in place.

## Install dependencies and run the tests

The original CPU runs used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and DuckDB 2.0.1. The three packages are pinned in [requirements.txt](../requirements.txt).

On macOS and Linux, use a fresh virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

In Windows PowerShell, use the virtual environment directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
```

For the remaining commands on Windows, replace `python` with `.\.venv\Scripts\python.exe`.

The suite skips three H5 integration tests if the licensed panel is unavailable. The other tests use synthetic data and saved aggregates.

## Rebuild the data and refit the models

The [data guide](../data/README.md) lists the sources, date ranges, filenames and required fields. The distribution excludes WRDS quotes, raw external series and individual contract forecasts. The first build of the daily predictors requires a base R installation with `Rscript` to extract the data in `rv5.rda`.

For **H5 and Tables 1–3**, place three files in `data/raw/` — `quotes.gz`, `index.gz` and `DTB3.csv`. You can then build the option panels, run a short test and reproduce H5 independently. Run `python reproduce.py surface` to estimate the daily surfaces for Tables 2–3. The data audit builds the Table 1 counts.

```bash
python -m data_tools.build --stage options --check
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

## Run individual stages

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

If `surface`, `panel` or `h5` stops early, repeat the same command. The code reuses compatible checkpoints and restarts any unfinished network from the beginning. When changing the data or specification, save previous panels and runs separately and use a fresh copy of the project. Keep `data/raw/`, `data/sources/`, `panel_spx/` and `runs/` private. This includes the per-contract predictions in `runs/private/h5/`. Inspect staged files before committing any new results.

## Comparing a refit with the archive

The saved settings record source paths and checksums from the original runs, before the project was split into modules. Differences in BLAS, floating-point arithmetic and revisions to external series can affect refits. [Methods and limitations](METHODS.md) documents the differences from the paper. Use the offline route to check the statistics computed from the archived runs.
