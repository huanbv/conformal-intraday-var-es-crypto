"""Walk-forward base forecasts of the IJF study: yearly refits with test years 2023, 2024, 2025 and January-September 2026.

For test year Y the model is trained on data up to the end of Y-2 and stopped early on Y-1. HAR is re-estimated every 24 hours on the last 180 days. Settings
are fixed in advance, not searched, so that no later data influence them. Besides log realized variance, LightGBM quantile models forecast the return
quantiles directly as a benchmark for value at risk. Output: results/wf_<Y>_<h>.parquet with val and test rows; finished files are skipped.

    python walkforward.py [--years 2023 2024 2025 2026] [--horizons 60 15 240]
"""
import argparse, json, time
import numpy as np
import pandas as pd
import torch
import experiment as E

GRU = dict(lr=1e-3, weight_decay=1e-5, batch=512, dropout=0.1, window=48, hidden=64, layers=1)
LGB = dict(learning_rate=0.05, num_leaves=63, min_child_samples=100, colsample_bytree=0.8, reg_lambda=1.0)
QR = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200, colsample_bytree=0.8, verbose=-1, n_jobs=4)
SEEDS, HAR_DAYS, QR_ROWS = [0, 1, 2], 180, 300_000
LEVELS = (0.05, 0.01)


def run(Y, h, max_epochs, n_seeds):
    import lightgbm as lgb
    t0 = time.time()
    E.TRAIN_END = pd.Timestamp(f"{Y - 1}-01-01", tz="UTC")
    E.VAL_END = pd.Timestamp(f"{Y}-01-01", tz="UTC")
    d = E.Data(h)
    df = d.df
    done = (df["time"] < pd.Timestamp(f"{Y + 1}-01-01", tz="UTC")).to_numpy() & df[f"ret{h}"].notna().to_numpy()
    va, te = d.val_mask.to_numpy() & done, d.test_mask.to_numpy() & done
    rows = np.flatnonzero(va | te)
    out = pd.DataFrame({"asset": df["asset"].to_numpy()[rows], "time": df["time"].to_numpy()[rows], "Y": Y, "h": h, "split": np.where(te[rows], "test", "val"),
                        "y": df[f"y{h}"].to_numpy()[rows], "ret": df[f"ret{h}"].to_numpy()[rows], "lrv_h": df[f"lrv{h}"].to_numpy()[rows],
                        "imputed_share60": df["imputed_share60"].to_numpy()[rows]})
    # HAR
    out["har"] = E.rolling_linear(d, "HAR", HAR_DAYS, pd.Series(va | te))[rows]
    # LightGBM on the standardized target
    preds = []
    X = np.c_[d.X[rows].cpu().numpy(), df["asset_id"].to_numpy()[rows]]
    for s in SEEDS[:n_seeds]:
        m, _ = E.lightgbm_fit(d, LGB, seed=s)
        preds.append(d.to_log(rows, m.predict(X)))
    out["lgb"] = np.mean(preds, 0)
    # GRU
    preds = []
    w = GRU["window"]
    for s in SEEDS[:n_seeds]:
        model, info = E.train_deep("GRU", GRU, d, seed=s, max_epochs=max_epochs)
        preds.append(d.to_log(rows, E.predict(model, d, rows, w)))
        del model
    out["gru"] = np.mean(preds, 0)
    # direct return quantiles
    tr = np.flatnonzero(d.train_mask.to_numpy() & df[f"ret{h}"].notna().to_numpy())
    tr = np.random.default_rng(0).choice(tr, min(QR_ROWS, len(tr)), replace=False)
    aid = df["asset_id"].to_numpy()
    sd = np.array([np.nanstd(df[f"ret{h}"].to_numpy()[tr[aid[tr] == a]]) for a in range(10)])
    Xtr = np.c_[d.X[tr].cpu().numpy(), aid[tr]]
    for a in LEVELS:
        q = lgb.LGBMRegressor(objective="quantile", alpha=a, random_state=0, **QR)
        q.fit(Xtr, df[f"ret{h}"].to_numpy()[tr] / sd[aid[tr]], categorical_feature=[Xtr.shape[1] - 1])
        out[f"qr{int(a * 100):02d}"] = q.predict(X) * sd[aid[rows]]
    out.to_parquet(E.OUT / f"wf_{Y}_{h}.parquet", index=False)
    print(f"Y={Y} h={h}: {len(out):,} rows, {(time.time() - t0) / 60:.1f} min; validation RMSE",
          {c: round(float(np.sqrt(((out[c] - out.y)[out.split == 'val'] ** 2).mean())), 4) for c in ("har", "lgb", "gru")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=[2023, 2024, 2025, 2026]); ap.add_argument("--horizons", nargs="*", type=int, default=[60, 15, 240])
    ap.add_argument("--max-epochs", type=int, default=20); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    for Y in a.years:
        for h in a.horizons:
            if not (E.OUT / f"wf_{Y}_{h}.parquet").exists():
                run(Y, h, a.max_epochs, a.seeds)
                torch.cuda.empty_cache()
