"""Fair-budget experiment of Sections 4 and 6: data splits, standardization, training, HAR-type rolling OLS, LightGBM and
Optuna search (TPE + successive halving) with an identical budget for every model.

    python experiment.py pilot                       # timing of one trial per model
    python experiment.py hpo --models LSTM GRU --trials 30 --horizon 60
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
# paths and device can be overridden (e.g. on Kaggle): EAAI_DATA, EAAI_OUT, EAAI_DEVICE
DATA_PATH = Path(os.environ.get("EAAI_DATA", ROOT / "data" / "dataset_5m.parquet"))
OUT = Path(os.environ.get("EAAI_OUT", ROOT / "results"))
DEVICE = torch.device(os.environ.get("EAAI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
SEQ = ["lrv15", "lrv60", "lrv240", "lrv1440", "lrv10080", "jump_share", "neg_share", "rq_ratio", "lvol_dt", "ltrades_dt",
       "taker_imb", "btc_lrv60", "eth_lrv60", "mkt_lrv60", "d_sin", "d_cos", "w_sin", "w_cos"]
HAR = ["lrv15", "lrv60", "lrv240", "lrv1440", "lrv10080"]
NO_SCALE = {"d_sin", "d_cos", "w_sin", "w_cos"}
TRAIN_END, VAL_END = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-10-01", tz="UTC")
MAX_H = 240
EPOCH_SAMPLES, VAL_SAMPLES = 100_000, 50_000
SEED = 2026
DEEP = ["LSTM", "GRU", "TCN", "Transformer", "PatchTST", "TFT", "HARNet", "ResidualHARLSTM", "HA-LSTM"]
LINEAR = ["HAR", "HAR-X", "HARQ"]


# ---------------------------------------------------------------------------------------------------------------
class Data:
    """Panel sorted by (asset, time) with standardized features and targets for one horizon."""

    def __init__(self, h, path=None):
        path = path or DATA_PATH
        df = pd.read_parquet(path).sort_values(["asset_id", "time"]).reset_index(drop=True)
        t = df["time"]
        self.h, self.df = h, df
        horizon = pd.Timedelta(minutes=MAX_H)
        warm = (df[HAR + [f"y{h}"]].notna().all(axis=1) & df["lvol_dt"].notna()
                & (df[f"imp_y{h}"] <= 0.5) & (df["imputed_share60"] <= 0.5))   # drop exchange-outage windows
        self.train_mask = warm & (t + horizon <= TRAIN_END)
        self.val_mask = warm & (t >= TRAIN_END) & (t + horizon <= VAL_END)
        self.test_mask = warm & (t >= VAL_END)
        # winsorize log realized variance (features and targets) from below at the 0.01% training quantile per asset,
        # which limits residual stale-price windows; thresholds come from training data only
        lv_cols = [c for c in df.columns if c.startswith("lrv") or c in ("y15", "y60", "y240", "btc_lrv60", "eth_lrv60", "mkt_lrv60")]
        trm = self.train_mask.to_numpy()
        aid = df["asset_id"].to_numpy()
        for c in lv_cols:
            v = df[c].to_numpy(np.float32).copy()
            for a in range(10):
                rows = aid == a
                lo = np.nanquantile(v[rows & trm], 1e-4)
                v[rows] = np.where(v[rows] < lo, lo, v[rows])
            df[c] = v
        X = df[SEQ].to_numpy(np.float32).copy()
        y = df[f"y{h}"].to_numpy(np.float32).copy()
        self.mu_y, self.sd_y = np.zeros(10, np.float32), np.ones(10, np.float32)
        for a in range(10):
            rows = (df["asset_id"] == a).to_numpy()
            tr = rows & self.train_mask.to_numpy()
            for j, c in enumerate(SEQ):
                if c in NO_SCALE: continue
                mu, sd = np.nanmean(X[tr, j]), np.nanstd(X[tr, j])
                X[rows, j] = (X[rows, j] - mu) / (sd if sd > 0 else 1.0)
            self.mu_y[a], self.sd_y[a] = np.nanmean(y[tr]), np.nanstd(y[tr])
            y[rows] = (y[rows] - self.mu_y[a]) / self.sd_y[a]
        self.X = torch.tensor(np.nan_to_num(np.clip(X, -10, 10)), device=DEVICE)
        self.y = torch.tensor(np.nan_to_num(y), device=DEVICE)
        self.har = self.X[:, [SEQ.index(c) for c in HAR]]
        self.how = torch.tensor(df["how"].to_numpy(np.int64), device=DEVICE)
        self.asset = torch.tensor(df["asset_id"].to_numpy(np.int64), device=DEVICE)
        self.pos_in_asset = df.groupby("asset_id").cumcount().to_numpy()

    def rows(self, mask, window):
        return np.flatnonzero(mask.to_numpy() & (self.pos_in_asset >= window - 1))

    def batch(self, rows, window):
        r = torch.as_tensor(rows, device=DEVICE)
        win = r[:, None] + torch.arange(-window + 1, 1, device=DEVICE)
        return self.X[win], self.har[r], self.how[r], self.asset[r], self.y[r]

    def to_log(self, rows, pred):
        a = self.df["asset_id"].to_numpy()[rows]
        return pred * self.sd_y[a] + self.mu_y[a]


# ---------------------------------------------------------------------------------------------------------------
def har_ols_init(d):
    """Pooled OLS of the standardized target on the standardized HAR inputs (training data), for HAR-initialized nets."""
    r = d.rows(d.train_mask, 1)
    Xh = np.c_[np.ones(len(r)), d.har[r].cpu().numpy()]
    return np.linalg.lstsq(Xh, d.y[r].cpu().numpy(), rcond=None)[0]


@torch.no_grad()
def predict(model, d, rows, window, bs=2048):
    model.eval()
    return np.concatenate([model(*d.batch(rows[i:i + bs], window)[:4]).cpu().numpy() for i in range(0, len(rows), bs)])


def train_deep(name, params, d, trial=None, max_epochs=20, patience=3, seed=0, log=None):
    from models import REGISTRY
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    window = params.get("window", 24)
    kw = {k: v for k, v in params.items() if k not in ("lr", "weight_decay", "batch", "window")}
    if name in ("HARNet", "ResidualHARLSTM"):
        kw["har_init"] = har_ols_init(d)
    model = REGISTRY[name](len(SEQ), window=window, **kw).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    tr = d.rows(d.train_mask, window)
    va_all = d.rows(d.val_mask, window)
    va = np.sort(np.random.default_rng(SEED).choice(va_all, min(VAL_SAMPLES, len(va_all)), replace=False))
    yv = d.y[va].cpu().numpy()
    best, wait, state, t0, hist = np.inf, 0, None, time.time(), []
    for ep in range(max_epochs):
        model.train()
        idx = rng.choice(tr, EPOCH_SAMPLES, replace=False)
        for i in range(0, len(idx), params["batch"]):
            x, har, how, a, y = d.batch(idx[i:i + params["batch"]], window)
            opt.zero_grad()
            nn.functional.mse_loss(model(x, har, how, a), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val = float(np.mean((predict(model, d, va, window) - yv) ** 2)); hist.append(val)
        if val < best - 1e-5:
            best, wait, state = val, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if trial is not None:
            import optuna
            trial.report(val, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if wait >= patience:
            break
    model.load_state_dict(state)
    info = {"best_val": best, "epochs": len(hist), "minutes": (time.time() - t0) / 60,
            "params": sum(p.numel() for p in model.parameters())}
    return model, info


# ---------------------------------------------------------------------------------------------------------------
def linear_design(d, name):
    df = d.df
    cols = HAR if name != "HAR-X" else [c for c in SEQ if c not in NO_SCALE]
    X = df[cols].to_numpy(np.float64)
    if name == "HARQ":
        X = np.c_[X, (df["rq_ratio"] - df["rq_ratio"][d.train_mask].mean()).to_numpy() * df["lrv15"].to_numpy()]
    if name == "HAR-X":
        hod = pd.get_dummies(df["time"].dt.hour, drop_first=True).to_numpy(np.float64)
        dow = pd.get_dummies(df["time"].dt.dayofweek, drop_first=True).to_numpy(np.float64)
        X = np.c_[X, hod, dow]
    return np.nan_to_num(np.c_[np.ones(len(X)), X])


def rolling_linear(d, name, window_days, eval_mask):
    """Per asset, re-estimate OLS every 24 h on the last `window_days` days of origins whose targets are complete."""
    df = d.df
    df_y = df[f"y{d.h}"].to_numpy(np.float64)
    X = linear_design(d, name)
    day = (df["time"] - pd.Timestamp("2021-01-01", tz="UTC")).dt.days.to_numpy()
    ok = ~np.isnan(df_y)
    pred = np.full(len(df), np.nan)
    for a in range(10):
        rows = np.flatnonzero((df["asset_id"] == a).to_numpy())
        Xa, ya, da, oka = X[rows], np.nan_to_num(df_y[rows]), day[rows], ok[rows]
        nd = da.max() + 1
        k = Xa.shape[1]
        XtX = np.zeros((nd, k, k)); Xty = np.zeros((nd, k))
        Xo, yo, do = Xa[oka], ya[oka], da[oka]            # rows are time-sorted, so each day is a contiguous block
        cut = np.flatnonzero(np.diff(do)) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(do)]):
            XtX[do[s]] = Xo[s:e].T @ Xo[s:e]; Xty[do[s]] = Xo[s:e].T @ yo[s:e]
        cX, cy = np.cumsum(XtX, 0), np.cumsum(Xty, 0)
        lag = int(np.ceil(MAX_H / 1440)) + 1      # only days whose targets are complete before the refit
        ev = np.flatnonzero(eval_mask.to_numpy()[rows])
        for dd in np.unique(da[ev]):
            hi, lo = dd - lag, dd - lag - window_days
            if hi < 1: continue
            A = cX[hi] - (cX[lo] if lo >= 0 else 0); b = cy[hi] - (cy[lo] if lo >= 0 else 0)
            beta = np.linalg.solve(A + 1e-8 * np.eye(k), b)
            sel = ev[da[ev] == dd]
            pred[rows[sel]] = Xa[sel] @ beta
    return pred


def lightgbm_fit(d, params, seed=0):
    import lightgbm as lgb
    cols = SEQ
    df = d.df
    tr = np.flatnonzero(d.train_mask.to_numpy())
    tr = np.random.default_rng(seed).choice(tr, min(500_000, len(tr)), replace=False)
    va = np.flatnonzero(d.val_mask.to_numpy())
    Xtr = np.c_[d.X[tr].cpu().numpy(), df["asset_id"].to_numpy()[tr]]; Xva = np.c_[d.X[va].cpu().numpy(), df["asset_id"].to_numpy()[va]]
    m = lgb.LGBMRegressor(n_estimators=3000, random_state=seed, verbose=-1, n_jobs=6, **params)
    m.fit(Xtr, d.y[tr].cpu().numpy(), eval_set=[(Xva, d.y[va].cpu().numpy())], categorical_feature=[len(cols)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    pred = m.predict(Xva)
    return m, float(np.mean((pred - d.y[va].cpu().numpy()) ** 2))


# ---------------------------------------------------------------------------------------------------------------
COMMON = lambda t: {"lr": t.suggest_float("lr", 1e-4, 3e-3, log=True), "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                    "batch": t.suggest_categorical("batch", [256, 512, 1024]), "dropout": t.suggest_float("dropout", 0.0, 0.3),
                    "window": t.suggest_categorical("window", [12, 24, 48, 96])}
SPACE = {
    "LSTM": lambda t: {**COMMON(t), "hidden": t.suggest_categorical("hidden", [32, 64, 128]), "layers": t.suggest_categorical("layers", [1, 2])},
    "GRU": lambda t: {**COMMON(t), "hidden": t.suggest_categorical("hidden", [32, 64, 128]), "layers": t.suggest_categorical("layers", [1, 2])},
    "TCN": lambda t: {**COMMON(t), "channels": t.suggest_categorical("channels", [32, 64, 128]), "kernel": t.suggest_categorical("kernel", [2, 3, 5])},
    "Transformer": lambda t: {**COMMON(t), "d_model": t.suggest_categorical("d_model", [32, 64, 128]), "heads": t.suggest_categorical("heads", [2, 4]),
                              "layers": t.suggest_categorical("layers", [1, 2, 3]), "ff": t.suggest_categorical("ff", [2, 4])},
    # reduced space for computational cost (channel-independent encoding is ~60x slower than an LSTM on this data):
    # fixed window of 48 origins, model dimension <= 64, at most two layers, stride >= 4
    "PatchTST": lambda t: {**{k: v for k, v in COMMON(t).items() if k != "window"}, "window": 48,
                           "patch": t.suggest_categorical("patch", [4, 8, 12]), "stride": t.suggest_categorical("stride", [4, 8]),
                           "d_model": t.suggest_categorical("d_model", [32, 64]), "heads": t.suggest_categorical("heads", [2, 4]),
                           "layers": t.suggest_categorical("layers", [1, 2])},
    "TFT": lambda t: {**COMMON(t), "hidden": t.suggest_categorical("hidden", [16, 32, 64]), "heads": t.suggest_categorical("heads", [1, 2, 4])},
    "HARNet": lambda t: {"lr": t.suggest_float("lr", 1e-4, 3e-3, log=True), "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                         "batch": t.suggest_categorical("batch", [256, 512, 1024]), "window": 1,
                         "filters": t.suggest_categorical("filters", [8, 16, 32]), "levels": t.suggest_categorical("levels", [3, 4, 5])},
    "ResidualHARLSTM": lambda t: {**COMMON(t), "hidden": t.suggest_categorical("hidden", [32, 64, 128]), "layers": t.suggest_categorical("layers", [1, 2])},
    "HA-LSTM": lambda t: {**COMMON(t), "hidden": t.suggest_categorical("hidden", [32, 64, 128]), "emb": t.suggest_categorical("emb", [4, 8, 16])},
}


def objective_factory(name, d):
    def obj(trial):
        if name in DEEP:
            p = SPACE[name](trial)
            if name == "TFT" and p["hidden"] % p["heads"]: p["heads"] = 1
            if name in ("Transformer", "PatchTST") and p["d_model"] % p["heads"]: p["heads"] = 2
            _, info = train_deep(name, p, d, trial=trial)
            trial.set_user_attr("info", info)
            return info["best_val"]
        if name in LINEAR:
            w = trial.suggest_int("window_days", 30, 720, log=True)
            pred = rolling_linear(d, name, w, d.val_mask)
            va = np.flatnonzero(d.val_mask.to_numpy())
            y = d.df[f"y{d.h}"].to_numpy()[va]; a = d.df["asset_id"].to_numpy()[va]
            return float(np.nanmean(((pred[va] - y) / d.sd_y[a]) ** 2))   # standardized scale, as for the deep models
        if name == "LightGBM":
            p = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                 "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
                 "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                 "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True)}
            return lightgbm_fit(d, p)[1]
    return obj


def run_hpo(models, horizon, trials):
    import optuna
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    d = Data(horizon)
    for name in models:
        storage = f"sqlite:///{(OUT / 'optuna.db').as_posix()}"
        study = optuna.create_study(study_name=f"{name}_h{horizon}", storage=storage, load_if_exists=True, direction="minimize",
                                    sampler=optuna.samplers.TPESampler(n_startup_trials=10, seed=SEED),
                                    pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=2, reduction_factor=3))
        # interrupted trials (marked FAIL) do not count towards the budget
        while (left := trials - len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])) > 0:
            study.optimize(objective_factory(name, d), n_trials=left, gc_after_trial=True, catch=(torch.cuda.OutOfMemoryError,))
        best = study.best_trial
        rec = {"model": name, "horizon": horizon, "best_value": best.value, "params": best.params,
               "info": best.user_attrs.get("info"), "n_trials": len(study.trials),
               "pruned": sum(t.state.name == "PRUNED" for t in study.trials)}
        with open(OUT / "hpo_best.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


def pilot():
    torch.set_num_threads(6)
    d = Data(60)
    print("rows train/val/test:", d.train_mask.sum(), d.val_mask.sum(), d.test_mask.sum(), flush=True)
    base = {"lr": 1e-3, "weight_decay": 1e-4, "batch": 512, "dropout": 0.1, "window": 24}
    extra = {"PatchTST": {"window": 48, "patch": 8, "stride": 4, "d_model": 64, "heads": 4, "layers": 2},
             "HARNet": {"window": 1, "filters": 16, "levels": 4}}
    for name in DEEP:
        t0 = time.time()
        _, info = train_deep(name, {**base, **extra.get(name, {})}, d, max_epochs=2, patience=99)
        print(f"{name}: {info['minutes'] / 2:.2f} min/epoch, params {info['params']:,}, val {info['best_val']:.4f}", flush=True)
    for name in LINEAR:
        t0 = time.time(); pred = rolling_linear(d, name, 365, d.val_mask)
        print(f"{name}: {time.time() - t0:.1f} s per evaluation", flush=True)
    t0 = time.time(); _, v = lightgbm_fit(d, {"learning_rate": 0.05, "num_leaves": 63})
    print(f"LightGBM: {(time.time() - t0) / 60:.1f} min, val {v:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "hpo"])
    ap.add_argument("--models", nargs="*", default=DEEP + LINEAR + ["LightGBM"])
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    pilot() if a.cmd == "pilot" else run_hpo(a.models, a.horizon, a.trials)
