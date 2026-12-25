# Online conformal calibration of intraday VaR and ES for cryptocurrencies under delayed feedback

Code, stored base forecasts, settings, search records and result summaries for the study "Online conformal calibration of intraday value at risk and expected shortfall for cryptocurrencies under delayed feedback".

The study calibrates value at risk (VaR) and expected shortfall (ES) online for ten cryptocurrencies at horizons of 15, 60 and 240 minutes. Test years are 2023, 2024, 2025 and January to September 2026.

## Contents

| Path | Content |
|---|---|
| `code/` | Data preparation, base forecasts, conformal calibration, benchmarks, backtests and numerical checks |
| `kaggle/IJF_Walkforward_Kaggle.ipynb` | Self-contained notebook that rebuilds the data and trains the base forecasts on a GPU |
| `results/wf_<year>_<horizon>.parquet` | **Stored base forecasts** (HAR, LightGBM, GRU and direct quantiles), 12 files, about 1 GB in total |
| `results/*.csv`, `results/tuned.json` | Result summaries behind the tables |
| `results/run1_initial_grid/`, `run2_before_qr_floor/`, `run3_before_benchmark_changes/` | Summaries of the earlier runs described in Appendix C |
| `data/meta.json` | Assets, horizons, number of rows and the realized-variance floor of each asset |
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
```

`run_all.py` runs `risk.py tune`, `risk.py run`, `analyze.py`, `rate_study.py`, `verify_repro.py` and `check_propositions.py` in order. It takes several hours on eight CPU cores and writes about 3 GB of origin-level files (`results/risk_*.parquet`), which are not stored here. `RISK_WORKERS` sets the number of processes and `EAAI_HIST` the folder of one-minute data.

To rebuild the base forecasts instead of using the stored ones, run `prepare_dataset.py` and then the Kaggle notebook (GPU recommended). Determinism across GPUs has not been checked, so small differences are possible.

Figures: `python plots/build_figures.py`, `python plots/fig_biblio.py` and `python plots/fig_results.py`. The first needs `data/dataset_5m.parquet` from `prepare_dataset.py`.

`patch_qr.py` and `patch_bench.py` applied later changes to existing origin-level files; `risk.py run` followed by `analyze.py` gives the same result.

## Where each result comes from

| Table or figure | File |
|---|---|
| Table 4 | `results/base_rmse.csv` |
| Tables 5, 6, 10, 11 and Fig. 11 | `results/risk_summary.csv` |
| Tables 7, 8 | `results/rate_study.csv`, `results/rate_dm.csv` |
| Table 9 | `results/tuned.json`, `results/risk_summary.csv` |
| Tables 12, 13 | `results/dm.csv`, `results/mcs.csv` |
| Table 14 and Fig. 13 | `results/conditional.csv` |
| Table 15 | `results/budget.csv` |
| Table 17 | `results/run1_initial_grid/`, `results/risk_summary.csv` |
| Fig. 12 | `results/murphy.csv` |
| Tables S1, S2 | `results/rv_intervals.csv`, `results/coherence.csv` |
| Figs. 2, S1, S2 | `bibliometric/` |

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
