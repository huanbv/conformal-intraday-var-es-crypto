# Margin adequacy and procyclicality in cryptocurrency markets: Online conformal calibration of intraday value at risk and expected shortfall

Code, stored base forecasts, settings, search records and result summaries for the study "Margin adequacy and procyclicality in cryptocurrency markets: Online conformal calibration of intraday value at risk and expected shortfall".

The study calibrates value at risk (VaR) and expected shortfall (ES) online for ten cryptocurrencies at horizons of 15, 60 and 240 minutes. Test years are 2023, 2024, 2025 and January to September 2026. The 1% forecasts are then used as margins and compared by collateral, uncovered loss and margin increases.

## Contents

| Path | Content |
|---|---|
| `code/` | Data preparation, base forecasts, conformal calibration, benchmarks, backtests and numerical checks |
| `kaggle/IJF_Walkforward_Kaggle.ipynb` | Self-contained notebook that rebuilds the data and trains the base forecasts on a GPU |
| `results/wf_<year>_<horizon>.parquet` | **Stored base forecasts** (HAR, LightGBM, GRU and direct quantiles), 12 files, about 1 GB in total |
| `results/*.csv`, `results/tuned.json` | Result summaries behind the tables |
| `results/run1_initial_grid/`, `run2_before_qr_floor/`, `run3_before_benchmark_changes/`, `run4_before_garch_fix/` | Summaries of the earlier runs described in Appendix C |
| `data/meta.json` | Assets, horizons, number of rows and the realized-variance floor of each asset |
| `data/events.csv` | Last days of the five crisis weeks (each week runs from six days before this day to its end; the last days are at least 30 days apart) |
| `plots/` | Figure scripts and the figures |
| `bibliometric/` | OpenAlex search records, concept counts and scripts of the literature map |

## Data

The one-minute spot klines are public and come from the [Binance archive](https://data.binance.vision). They are not redistributed here; `code/download_history.py` downloads them to `data/hist_1m/` (about 1.5 GB). The ten pairs are BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LTC, LINK and DOT against USDT, from January 2021 to September 2026.

Columns of the base forecast files: `asset`, `time` (forecast origin, UTC), `Y` (test year), `h` (horizon in minutes), `split` (`val` or `test`), `y` (log average realized variance over the horizon), `ret` (return over the horizon, %), `lrv_h` (lagged log realized variance), `imputed_share60`, `har`, `lgb`, `gru` (forecasts of `y`), `qr05`, `qr01` (direct quantile forecasts of `ret`).

## Reproducing the results

Python 3.12 was used.

```bash
pip install -r requirements.txt
cd code
python download_history.py     # one-minute klines -> data/hist_1m/
python run_all.py              # calibration, benchmarks and evaluation from the stored base forecasts
python margin.py               # margin comparison (about one minute; reads the origin-level files of run_all.py)
python margin_ci.py            # bootstrap intervals and results by test year for the extra collateral (about half a minute)
python margin_policy.py        # margins with a 25% weight on the stressed level, and the check without 10-11 October 2025
python margin_checks.py garch  # monthly GARCH refits (about ten minutes); then: python margin_checks.py summary (about two minutes)
```

`run_all.py` runs `risk.py tune`, `risk.py run`, `analyze.py`, `rate_study.py`, `verify_repro.py` and `check_propositions.py` in order. It takes several hours on eight CPU cores and writes about 3 GB of origin-level files (`results/risk_*.parquet`), which are not stored here. `RISK_WORKERS` sets the number of processes and `EAAI_HIST` the folder of one-minute data.

To rebuild the base forecasts instead of using the stored ones, run `prepare_dataset.py` and then the Kaggle notebook (GPU recommended). Determinism across GPUs has not been checked, so small differences are possible.

Figures: `python plots/build_figures.py`, `python plots/fig_biblio.py` and `python plots/fig_results.py`. The first needs `data/dataset_5m.parquet` from `prepare_dataset.py`.

`patch_qr.py` and `patch_bench.py` applied later changes to existing origin-level files; `risk.py run` followed by `analyze.py` gives the same result.

## Where each result comes from

| Table or figure | File |
|---|---|
| Table 3 | `results/base_rmse.csv` |
| Tables 4, 5, 9, 10 and Fig. 8 | `results/risk_summary.csv` |
| Tables 6, 7 | `results/rate_study.csv`, `results/rate_dm.csv` |
| Table 8 | `results/tuned.json`, `results/risk_summary.csv` |
| Tables 11, 12 | `results/dm.csv`, `results/mcs.csv` |
| Table 13 and Fig. 9 | `results/conditional.csv` |
| Table 14 and Fig. 10 | `results/margin.csv` |
| Table 15 | `results/margin_buffer.csv` |
| Table 17 | `results/run1_initial_grid/`, `results/risk_summary.csv` |
| Tables S2, S4 | `results/coherence.csv`, `results/rv_intervals.csv` |
| Table S3 | `results/budget.csv` |
| Tables S5, S6 | `results/margin.csv`, `results/margin_dm.csv` |
| Table S7 | `results/margin_ci.csv` |
| Tables S8, S9 | `results/risk_summary.csv`, `results/backtest_phases.csv` |
| Tables S10, S11, S12 | `results/margin_checks_garch.csv`, `results/margin_checks_weeks.csv`, `results/margin_checks_frozen.csv` |
| Simple returns (Section 7.6) | `results/margin_checks_simple.csv` |
| Fig. S6 | `results/murphy.csv` |
| Figs. S1 to S3 | `bibliometric/` |

In `margin.csv` and `margin_crash.csv`, `extra_ref` is the extra collateral reported in the article, relative to the mean margin of the reference; `extra` is the earlier measure, relative to the mean margin of the method itself (Appendix C).

## Method names in the result files

| Name | Method |
|---|---|
| `rolling` | Rolling quantile |
| `aci`, `aci_ds`, `aci_ps`, `aci_da` | ACI, horizon-scaled rate, phase split, drift-adjusted |
| `aci_ps_escal` | Phase split with ES correction |
| `HS`, `QR-LGBM` | Historical simulation, direct quantile (LightGBM) |
| `mondrian` | Mondrian calibration |
| `pid` | Quantile tracker |
| `agaci` | Aggregated ACI |
| `EWMA-N`, `GARCH-FHS`, `FZ-GAS` | EWMA with normal quantiles, GARCH with filtered historical simulation, FZ-GAS |
