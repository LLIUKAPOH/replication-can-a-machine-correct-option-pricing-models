# Building the SPX data panels

The aggregates in [results](../results/) are sufficient to verify the reported statistics. Refitting the models requires your own OptionMetrics exports from WRDS. Raw inputs and local panels are excluded from the repository. The scripts work offline.

| Stage | Inputs | Outputs in `panel_spx/` | Used for |
|---|---|---|---|
| `options` | Three files in `data/raw/` | `options.parquet` | Tables 1–3, H1–H3 and option quotes for H4 |
| `options` | The same three files | `options_train_parity.parquet` | Parity check and H5 |
| `controls` | Standard panel, original option chain, DTB3 and `data/sources/` | `daily.parquet`, `rv5_oxford.parquet`, `daily_extended.parquet` | Table 4 and H4 |

## 1. Option quotes, index levels and interest rates

Select European SPX options, **SECID 108105**, from January 4, 2016 through June 28, 2019. A longer archive is also acceptable. Download the complete call and put chain, including zero-volume quotes, in-the-money options and maturities as short as two days. These observations are needed for put–call parity and the additional daily predictors.

Export gzipped, comma-separated UTF-8 CSV files from WRDS. Use lowercase headers and `YYYY-MM-DD` dates. The first two fields in the quotes file must be unquoted `secid,date`. Keep each record on one line. Retain the original strike units of one-thousandth of an index point. The `am_settlement` indicator takes values 0 and 1.

| File | Source | Required columns |
|---|---|---|
| `data/raw/quotes.gz` | [WRDS](https://wrds-www.wharton.upenn.edu/) → OptionMetrics → IvyDB US → Options → Option Prices | `secid,date,optionid,exdate,cp_flag,am_settlement,strike_price,best_bid,best_offer,volume,exercise_style,impl_volatility` |
| `data/raw/index.gz` | OptionMetrics → IvyDB US → Securities → Security Prices | `secid,date,close` |
| `data/raw/DTB3.csv` | [FRED DTB3](https://fred.stlouisfed.org/series/DTB3), in percentage points | `observation_date,DTB3` |

Download the rate and spread components starting on December 31, 2015 or earlier. FRED files use ISO dates and two columns named `observation_date` and the series identifier. Missing values can be blank or a period. On bond market holidays, the code carries forward the most recent available observation.

Run the commands below from the project root after [installing the dependencies](../docs/REPRODUCE.md#install-dependencies-and-run-the-tests). The `--check` flag checks file availability and headers for panels that still need to be built. The build itself validates values and trading dates.

```bash
python -m data_tools.build --stage options --check
python -m data_tools.build --stage options
```

The [option preparation script](../data_tools/prepare_options.py) retains rows with `mid >= 0.125`. The main analysis requires `mid > 0.125`, positive volume, out-of-the-money options based on spot, a five-point strike grid, 20–240 days to expiration and S/K between 0.8 and 1.6. The code subtracts one day for AM settlement and checks European option price bounds. It divides DTB3 by 100. We use closing index levels from WRDS. The paper uses Bloomberg.

For each date, expiration and settlement convention, the code selects the call–put pair with a shared strike closest to the index level. It estimates the dividend yield q from put–call parity and inverts the Black–Scholes price at the bid–ask midpoint to recover market IV. Parquet files store interest rates and IV as decimals. Reports express IV in percentage points.

### Why build two panels?

In the standard same-day interpolation exercise, a hidden quote entered the calculation of q for 283,768 of 743,524 training IVs. H5 restricts both legs of the parity calculation to visible strikes divisible by ten, then recomputes price bounds and target IVs. Compare `post_bounds.strict.train_quotes_using_test_mid` in the [standard audit](../results/data/options_review.parity.json) and the [H5 audit](../results/data/options_train_parity.parity.json). The H5 count is zero.

## 2. Daily predictors for H4

Place the following files in `data/sources/`. Include observations through June 28, 2019. VIX, EPU, ADS and LTV must cover all 878 SPX sessions with no missing values.

| Files | Sources and format |
|---|---|
| `VIXCLS.csv`, `USEPUINDXD.csv` | [VIX](https://fred.stlouisfed.org/series/VIXCLS) and [daily EPU](https://fred.stlouisfed.org/series/USEPUINDXD), using the same FRED format as DTB3 |
| `DGS10.csv`, `DGS3MO.csv`, `DBAA.csv` | [DGS10](https://fred.stlouisfed.org/series/DGS10), [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO), [DBAA](https://fred.stlouisfed.org/series/DBAA). We use changes in DGS10 − DGS3MO and DBAA − DGS10 in percentage points. |
| `ADS.csv` | [Philadelphia Fed](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/ads). Export the revised daily series as `date,ads_revised` using ISO dates and a decimal point. |
| `LTV.csv`, `SPOTVOL.csv` | [Cboe LTV](https://cdn.cboe.com/api/global/us_indices/daily_prices/LTV_History.csv) and [Cboe SPOTVOL](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPOTVOL_History.csv). Keep `DATE,CLOSE` with dates in `MM/DD/YYYY` format. |
| `rv5.rda` | Extract `data/rv5.rda` with the Oxford-Man SPX series from the [rumidas](https://cran.r-project.org/package=rumidas) source package. The first extraction requires `Rscript` from base R. The script skips this step if `panel_spx/rv5_oxford.parquet` already exists. |
| `spy.zip` | [One-minute SPY data](https://www.kaggle.com/datasets/gratefuldata/intraday-stock-data-1-min-sp-500-200821). Place `1_min_SPY_2008-2021.csv` with a header at the archive root. Columns 2, 3 and 6 contain the timestamp (`YYYYMMDD HH:MM:SS`), open and close. The session starts at 07:30 in this export. |

After building the option panels, run the following commands.

```bash
python -m data_tools.build --stage controls --check
python -m data_tools.build --stage controls
```

If all inputs are available, `python -m data_tools.build --stage all` runs both stages in order. It reuses existing Parquet files. When changing sources, use a fresh project copy to avoid mixing data versions.

The [daily panel](../data_tools/build_daily.py) uses same-day observations and revised ADS data. H4 therefore measures conditional surface estimation. Five-minute SPY variance replaces two missing RV5 observations. Short-term ATM IV replaces SPOTVOL on February 5, 2018. The LTP proxy uses the local slope of put prices near 90% of spot. These inputs may differ from those used by the authors. Revisions to historical series can affect the results.

## 3. Validate the output

The [audit](../data_tools/audit.py) runs automatically. Run `python -m data_tools.audit` to repeat it. Compare the files in `runs/data_audit/` with [Table 1](../results/data/table1_counts.csv) and the [strike overlap report](../results/data/parity_overlap.csv).

| Check | Reference count |
|---|---:|
| SPX trading dates | 878 |
| Options with `mid >= 0.125` | 1,271,354 |
| Quotes excluded exactly at the cutoff | 4,160 |
| Options with `mid > 0.125` | 1,267,194 |
| H4 training observations in 2016–2017 | 604,749 |
| H4 test observations from January 2, 2018 | 662,445 |
| Hidden quotes for interpolation over 878 days | 523,670 |

The paper reports 1,267,191 observations. Our strict sample has three additional observations in the short-term OTMP group. We chose the strict cutoff because its counts were closer to those in the paper. If sample sizes differ, the code stops before comparing estimates with the reference. To check the keys manually after both stages, run [panel.sql](../data_tools/panel.sql) in DuckDB from the project root.
