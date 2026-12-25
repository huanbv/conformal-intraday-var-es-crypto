"""Build the five-minute-origin dataset of the IJF study from 1-minute candles (archive 2021-01..2026-09 only, no live data).

Origin tau = end of a five-minute candle (a multiple of five minutes, UTC). Every feature uses candles that closed by tau;
targets use the next h minutes.  Output: data/dataset_5m.parquet (one row per asset x origin) and data/meta.json.

    python prepare_dataset.py
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "DOTUSDT"]
START = pd.Timestamp("2021-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-01-01", tz="UTC")     # floor of squared returns from the first training year only (walk-forward)
HIST = Path(os.environ.get("EAAI_HIST", ROOT / "data" / "hist_1m"))
SCALES = [15, 60, 240, 1440, 10080]                  # HAR windows in minutes
HORIZONS = [15, 60, 240]
WEEK_ORIGINS = 7 * 24 * 12


def load_minutes(sym):
    hist = pd.read_parquet(HIST / f"{sym}.parquet")
    live = hist.iloc[:0]
    keep = ["open_time", "open", "high", "low", "close", "volume", "trades", "taker_buy_base"]
    src = pd.concat([hist[keep].assign(live=0, live_src=0),
                     live[keep].assign(live=1, live_src=(live["source"] == "live").astype(int)) if len(live) else None])
    src = src.drop_duplicates("open_time", keep="last")
    src["time"] = pd.to_datetime(src["open_time"], unit="ms", utc=True)
    src = src.set_index("time").sort_index()
    end = src.index.max()
    grid = pd.date_range(START, end, freq="1min")
    df = src.reindex(grid)
    df["imputed"] = df["close"].isna().astype(np.int8)
    df["close"] = df["close"].ffill().bfill()
    for c in ("open", "high", "low"):
        df[c] = df[c].fillna(df["close"])
    for c in ("volume", "trades", "taker_buy_base", "live", "live_src"):
        df[c] = df[c].fillna(0.0)
    # minutes without any trade (trading halts reported as zero-volume candles) carry no price information either
    df["imputed"] = ((df["imputed"] == 1) | (df["trades"] == 0)).astype(np.int8)
    return df


def window_sum(x, m):
    """Sum of the last m values ending at each index (NaN until m values exist)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[m - 1:] = c[m:] - c[:-m]
    return out


def forward_mean(x, h):
    """Mean of the next h values after each index."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    n = len(x)
    out[:n - h] = (c[1 + h:] - c[1:n - h + 1]) / h
    return out


def asset_frame(sym, df):
    r = 100 * np.log(df["close"]).diff().fillna(0.0).to_numpy()
    r2 = r ** 2
    floor = np.quantile(r2[(df.index < TRAIN_END) & (r2 > 0)], 0.01)  # 1st percentile of positive squared returns
    r2f = np.maximum(r2, floor)
    absr = np.abs(r)
    bvterm = np.concatenate([[0.0], absr[1:] * absr[:-1]])
    neg = r2 * (r < 0)
    # origin = end of minute bar i when (i + 1) is a multiple of five minutes
    t_end = df.index + pd.Timedelta(minutes=1)
    is_origin = (t_end.minute % 5 == 0)
    idx = np.flatnonzero(is_origin)
    f = {"time": t_end[idx], "asset": sym}
    for m in SCALES:
        f[f"lrv{m}"] = np.log(window_sum(r2f, m) / m)[idx]
    rv60 = window_sum(r2f, 60)
    bv60 = (np.pi / 2) * (60 / 59) * window_sum(bvterm, 60)
    f["jump_share"] = (np.maximum(rv60 - bv60, 0) / rv60)[idx]
    f["neg_share"] = (window_sum(neg, 60) / rv60 - 0.5)[idx]
    rq15 = (15 / 3) * window_sum(r ** 4, 15)
    f["rq_ratio"] = (np.sqrt(np.maximum(rq15, 0)) / window_sum(r2f, 15))[idx]
    vol60, trd60, tb60 = (window_sum(df[c].to_numpy(), 60)[idx] for c in ("volume", "trades", "taker_buy_base"))
    lv, lt = np.log1p(vol60), np.log1p(trd60)
    f["lvol_dt"] = lv - pd.Series(lv).rolling(WEEK_ORIGINS, min_periods=WEEK_ORIGINS // 2).mean().to_numpy()
    f["ltrades_dt"] = lt - pd.Series(lt).rolling(WEEK_ORIGINS, min_periods=WEEK_ORIGINS // 2).mean().to_numpy()
    f["taker_imb"] = np.where(vol60 > 0, tb60 / np.where(vol60 > 0, vol60, 1) - 0.5, 0.0)
    f["imputed_share60"] = (window_sum(df["imputed"].to_numpy().astype(float), 60) / 60)[idx]
    f["live"] = df["live"].to_numpy()[idx]
    f["all_live_60"] = (window_sum(df["live_src"].to_numpy(), 60) == 60)[idx].astype(np.int8)
    imp = df["imputed"].to_numpy().astype(float)
    for h in HORIZONS:
        f[f"y{h}"] = np.log(forward_mean(r2f, h))[idx]
        f[f"imp_y{h}"] = forward_mean(imp, h)[idx]          # share of imputed minutes in the target window
        lp = np.log(df["close"].to_numpy())
        ret = np.full(len(lp), np.nan); ret[:-h] = 100 * (lp[h:] - lp[:-h])
        # origin = end of bar i: the price at the origin is the close of bar i, the return runs over the next h minutes
        f[f"ret{h}"] = ret[idx]
    out = pd.DataFrame(f)
    out.attrs["floor"] = float(floor)
    return out


def calendar(t):
    d = t.hour * 60 + t.minute                 # minute of day of the first forecast minute
    w = t.dayofweek
    return pd.DataFrame({"d_sin": np.sin(2 * np.pi * d / 1440), "d_cos": np.cos(2 * np.pi * d / 1440),
                         "w_sin": np.sin(2 * np.pi * w / 7), "w_cos": np.cos(2 * np.pi * w / 7),
                         "how": (w * 24 + t.hour).astype(np.int16)}, index=t)


def main():
    frames, floors = [], {}
    for sym in SYMBOLS:
        df = load_minutes(sym)
        a = asset_frame(sym, df)
        floors[sym] = a.attrs["floor"]
        frames.append(a)
        print(f"{sym}: {len(a):,} origins, last {a.time.max()}", flush=True)
    data = pd.concat(frames, ignore_index=True)
    wide = data.pivot(index="time", columns="asset", values="lrv60")
    cross = pd.DataFrame({"btc_lrv60": wide["BTCUSDT"], "eth_lrv60": wide["ETHUSDT"], "mkt_lrv60": wide.mean(axis=1)})
    data = data.join(cross, on="time")
    cal = calendar(pd.DatetimeIndex(data["time"]))
    data = pd.concat([data.reset_index(drop=True), cal.reset_index(drop=True)], axis=1)
    data["asset_id"] = data["asset"].map({s: i for i, s in enumerate(SYMBOLS)}).astype(np.int8)
    fcols = [c for c in data.columns if c not in ("time", "asset")]
    data[fcols] = data[fcols].astype({c: np.float32 for c in fcols if c not in ("how", "asset_id", "live", "all_live_60")})
    data.to_parquet(ROOT / "data" / "dataset_5m.parquet", index=False)
    meta = {"floors": floors, "scales": SCALES, "horizons": HORIZONS, "rows": len(data),
            "first": str(data.time.min()), "last": str(data.time.max())}
    (ROOT / "data" / "meta.json").write_text(json.dumps(meta, indent=1))
    print("rows", len(data), "columns", len(data.columns))


if __name__ == "__main__":
    main()
