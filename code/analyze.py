"""Evaluation on top of risk.py: coherence across horizons (direction B), risk budget (direction D), conditional calibration and crisis windows (direction C),
predictive-ability tests, intervals for log realized variance, base accuracy and Murphy diagrams. Tables use the LightGBM base, which was fixed before the evaluation.

    python analyze.py          # writes base_rmse, coherence, budget, conditional, dm, mcs, rv_intervals, murphy (csv) to results/
"""
import itertools, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import conformal as C
import risk as R

RES = R.RES
ROOT = Path(__file__).resolve().parents[1]
YEARS = [int(y) for y in os.environ.get("IJF_YEARS", "2023,2024,2025,2026").split(",")]
BASE = "lgb"
CONF = ["rolling", "aci", "aci_ds", "aci_ps", "aci_ps_escal", "aci_da", "pid", "agaci", "mondrian"]
BENCH = ["HS", "EWMA-N", "GARCH-FHS", "QR-LGBM", "FZ-GAS"]
REF = "aci_ps_escal"
BUDGET = {15: 0.5, 60: 1.0, 240: 2.0}        # per cent, fixed in advance
COSTS = (0.02, 0.10)                          # per cent per unit of turnover (2 and 10 basis points)
RV_ALPHA, RV_BUF = 0.10, 2016


def col(kind, m):
    return f"{kind}|{'none' if m in BENCH else BASE}|{m}"


def available(h, a):
    f = RES / f"risk_{int(a * 100):02d}_{h}.parquet"
    return f if f.exists() else None


def read_risk(h, a, methods):
    f = available(h, a)
    import pyarrow.parquet as pq
    have = set(pq.read_schema(f).names)
    ms = [m for m in methods if col("v", m) in have]
    d = pd.read_parquet(f, columns=["asset", "time", "ret"] + [col(k, m) for m in ms for k in "ve"])
    return d, ms


def horizons(a):
    return [h for h in R.HORIZONS if available(h, a)]


# ---- base accuracy -----------------------------------------------------------------------------------------
def base_accuracy():
    rows = []
    for Y, h in itertools.product(YEARS, R.HORIZONS):
        f = RES / f"wf_{Y}_{h}.parquet"
        if not f.exists(): continue
        d = pd.read_parquet(f, columns=["split", "y", "har", "lgb", "gru"])
        d = d[d.split == "test"]
        rows.append(dict(Y=Y, h=h, **{c: float(np.sqrt(np.nanmean((d[c] - d.y) ** 2))) for c in R.BASES}))
    pd.DataFrame(rows).to_csv(RES / "base_rmse.csv", index=False)


# ---- direction B -------------------------------------------------------------------------------------------
def coherence():
    rows = []
    for a in R.LEVELS:
        hs = horizons(a)
        if len(hs) < 2: continue
        frames = {h: read_risk(h, a, CONF + BENCH) for h in hs}
        ms = sorted(set.intersection(*[set(frames[h][1]) for h in hs]), key=(CONF + BENCH).index)
        for m in ms:
            merged = None
            for h in hs:
                x = frames[h][0][["asset", "time", "ret", col("v", m), col("e", m)]].rename(columns={"ret": f"r{h}", col("v", m): f"v{h}", col("e", m): f"e{h}"})
                merged = x if merged is None else merged.merge(x, on=["asset", "time"])
            merged = merged.dropna()
            V, E = merged[[f"v{h}" for h in hs]].to_numpy(float), merged[[f"e{h}" for h in hs]].to_numpy(float)
            Vs, Es = np.sort(V, 1), np.sort(E, 1)
            out = dict(alpha=a, method=m, n=len(merged), reversal_var=float((np.diff(V, axis=1) < 0).any(1).mean()), reversal_es=float((np.diff(E, axis=1) < 0).any(1).mean()))
            for i, h in enumerate(hs):
                r = merged[f"r{h}"].to_numpy(float)
                out.update({f"hit_{h}": float((r < -V[:, i]).mean()), f"hit_sorted_{h}": float((r < -Vs[:, i]).mean()),
                            f"fz0_{h}": float(np.mean(R.fz0(r, V[:, i], E[:, i], a))), f"fz0_sorted_{h}": float(np.mean(R.fz0(r, Vs[:, i], Es[:, i], a)))})
            rows.append(out)
    pd.DataFrame(rows).to_csv(RES / "coherence.csv", index=False)


# ---- direction D -------------------------------------------------------------------------------------------
def budget():
    rows = []
    for h in horizons(0.05):
        d, ms = read_risk(h, 0.05, CONF + BENCH)
        step, B = h // 5, BUDGET[h]
        for m in ms:
            for asset, g in d.groupby("asset", observed=True):
                g = g.dropna(subset=[col("v", m)]).sort_values("time").iloc[::step]
                if not len(g): continue
                v, r = g[col("v", m)].to_numpy(float), g.ret.to_numpy(float)
                w = np.minimum(B / np.maximum(v, 1e-9), 1.0)
                pnl = w * r
                years = (g.time.iloc[-1] - g.time.iloc[0]) / pd.Timedelta(days=365.25)
                turn = np.abs(np.diff(w)).sum() / max(years, 1e-9)
                rows.append(dict(h=h, method=m, asset=asset, breach=float((pnl < -B).mean()), exposure=float(w.mean()), worst=float(pnl.min()), turnover=float(turn), **{f"cost_{int(c * 100)}bp": float(turn * c) for c in COSTS}))
    pd.DataFrame(rows).to_csv(RES / "budget.csv", index=False)


# ---- direction C and crisis windows ---------------------------------------------------------------------------
def conditional():
    ev = pd.read_csv(ROOT / "manuscript" / "figures" / "events.csv") if (ROOT / "manuscript" / "figures" / "events.csv").exists() else pd.read_csv(ROOT / "manuscript" / "events.csv")
    ends = pd.to_datetime(ev.iloc[:, 0], utc=True)
    rows = []
    for a, h in itertools.product(R.LEVELS, R.HORIZONS):
        if not available(h, a): continue
        d, ms = read_risk(h, a, CONF + BENCH)
        wf = R.load(h, YEARS)[["asset", "time", "lgb"]]
        wf["sig"] = np.sqrt(h * np.exp(wf.lgb.to_numpy(float)))
        wf["ter"] = np.concatenate([R.groups(g.sig.to_numpy(float), h // 5) for _, g in wf.groupby("asset", observed=True, sort=False)])
        d = d.merge(wf[["asset", "time", "ter"]], on=["asset", "time"])
        t = pd.DatetimeIndex(d.time)
        crisis = np.zeros(len(d), bool)
        for e in ends:
            crisis |= np.asarray((t > e - pd.Timedelta(days=7)) & (t <= e))
        masks = {"low": d.ter == 0, "middle": d.ter == 1, "high": d.ter == 2, "weekday": t.dayofweek < 5, "weekend": t.dayofweek >= 5, "crisis": crisis}
        r = d.ret.to_numpy(float)
        for m in ms:
            v, e = d[col("v", m)].to_numpy(float), d[col("e", m)].to_numpy(float)
            for name, mk in masks.items():
                k = np.asarray(mk) & ~np.isnan(v) & ~np.isnan(e)
                if not k.any(): continue
                x = r[k] < -v[k]
                rows.append(dict(alpha=a, h=h, method=m, group=name, n=int(k.sum()), hit=float(x.mean()), es_ratio=float(np.mean(-r[k][x] / e[k][x])) if x.any() else np.nan))
    pd.DataFrame(rows).to_csv(RES / "conditional.csv", index=False)


# ---- tests ---------------------------------------------------------------------------------------------------
def nw_t(x, lags):
    x = x - 0.0
    T = len(x); m = x.mean(); u = x - m
    var = u @ u / T
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    return m / np.sqrt(max(var, 1e-18) / T)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); cur = 0.0
    for i, j in enumerate(o):
        cur = max(cur, min(1.0, (len(p) - i) * p[j])); out[j] = cur
    return out


def mcs(L, B=2000, block=5, level=0.10, seed=0):
    """Model confidence set with the T_max statistic of Hansen et al. and a moving-block bootstrap on daily mean losses."""
    rng = np.random.default_rng(seed); T, K = L.shape
    starts = rng.integers(0, T - block + 1, (B, T // block + 1))
    idx = (starts[..., None] + np.arange(block))[:, :, :].reshape(B, -1)[:, :T]
    Lb = L[idx].mean(1)                           # B x K
    keep = list(range(K)); pvals = np.full(K, np.nan); pmax = 0.0
    while len(keep) > 1:
        Lm, Bm = L[:, keep].mean(0), Lb[:, keep]
        d, db = Lm - Lm.mean(), Bm - Bm.mean(1, keepdims=True) - (Lm - Lm.mean())
        se = np.sqrt((db ** 2).mean(0))
        t, tb = d / se, (db / se).max(1)
        i = int(np.argmax(t)); p = float((tb >= t[i]).mean()); pmax = max(pmax, p)
        pvals[keep[i]] = pmax
        if p >= level: break
        keep.pop(i)
    for k in keep:
        pvals[k] = 1.0 if len(keep) == 1 else pmax
    return keep, pvals


def tests():
    dm, ms_rows = [], []
    for a, h in itertools.product(R.LEVELS, R.HORIZONS):
        if not available(h, a): continue
        d, ms = read_risk(h, a, CONF + BENCH)
        r = d.ret.to_numpy(float)
        ok = np.all([~np.isnan(d[col(k, m)].to_numpy(float)) for m in ms for k in "ve"], axis=0)
        fz, pb = {}, {}
        t = d.time[ok]
        for m in ms:
            v, e = d[col("v", m)].to_numpy(float)[ok], d[col("e", m)].to_numpy(float)[ok]
            fz[m] = pd.Series(R.fz0(r[ok], v, e, a)).groupby(t.to_numpy()).mean()
            u = r[ok] + v
            pb[m] = pd.Series(np.maximum(a * u, (a - 1) * u)).groupby(t.to_numpy()).mean()
        for loss, tab in (("fz0", fz), ("pinball", pb)):
            df = pd.DataFrame(tab)
            ref = REF if loss == "fz0" else "aci_ps"
            if ref not in df: continue
            rows = []
            for m in df.columns:
                if m == ref: continue
                ts = nw_t((df[m] - df[ref]).to_numpy(), h // 5 + 12)
                rows.append(dict(alpha=a, h=h, loss=loss, reference=ref, method=m, mean_diff=float((df[m] - df[ref]).mean()), t=float(ts), p=float(2 * stats.norm.sf(abs(ts)))))
            for row, pa in zip(rows, holm([x["p"] for x in rows])):
                row["p_holm"] = float(pa)
            dm += rows
            daily = df.groupby(pd.DatetimeIndex(df.index).floor("D")).mean()
            keep, pv = mcs(daily.to_numpy())
            ms_rows += [dict(alpha=a, h=h, loss=loss, method=m, in_mcs=i in keep, p_mcs=float(pv[i]), mean_loss=float(df[m].mean())) for i, m in enumerate(df.columns)]
    pd.DataFrame(dm).to_csv(RES / "dm.csv", index=False)
    pd.DataFrame(ms_rows).to_csv(RES / "mcs.csv", index=False)


# ---- intervals for log realized variance ------------------------------------------------------------------------
def _rv_one(args):
    asset, g, h, tuned = args
    d = h // 5; start = RV_BUF + d + 1; te = (g.split == "test").to_numpy(); y = g.y.to_numpy(float)
    rows = []
    for base in R.BASES:
        f = g[base].to_numpy(float); s = np.abs(y - f)
        for m in R.METHODS:
            q = C.run_method(m, s, d, RV_ALPHA, RV_BUF, start, tuned.get(m, 0.0))[0]
            k = te & np.isfinite(q)
            miss = np.maximum(s[k] - q[k], 0)
            rows.append(dict(h=h, asset=asset, base=base, method=m, coverage=float((s[k] <= q[k]).mean()), width=float(2 * q[k].mean()), winkler=float((2 * q[k] + 2 / RV_ALPHA * miss).mean())))
    return rows


def rv_intervals():
    import json
    tuned = json.load(open(RES / "tuned.json"))["0.05"]      # intervals at level 0.10 use the rates of the nearest level tuned
    rows = []
    for h in R.HORIZONS:
        if not all((RES / f"wf_{Y}_{h}.parquet").exists() for Y in YEARS): continue
        d = R.load(h, YEARS)
        jobs = [(k, g.reset_index(drop=True), h, tuned) for k, g in d.groupby("asset", observed=True)]
        with ProcessPoolExecutor(int(os.environ.get("RISK_WORKERS", 6))) as ex:
            for r in ex.map(_rv_one, jobs): rows += r
    pd.DataFrame(rows).to_csv(RES / "rv_intervals.csv", index=False)


# ---- Murphy diagram -----------------------------------------------------------------------------------------------
def murphy(h=60, a=0.05, grid=80):
    if not available(h, a): return
    d, ms = read_risk(h, a, ["aci_ps", "aci_ds", "rolling", "HS", "GARCH-FHS", "QR-LGBM", "FZ-GAS"])
    r = d.ret.to_numpy(float)
    ok = np.all([~np.isnan(d[col("v", m)].to_numpy(float)) for m in ms], axis=0)
    qs = np.nanquantile(-d[col("v", ms[0])].to_numpy(float)[ok], [0.001, 0.999])
    th = np.linspace(qs[0], qs[1], grid)
    rows = []
    for m in ms:
        x = -d[col("v", m)].to_numpy(float)[ok]; y = r[ok]
        hit = (y < x).astype(float) - a
        for t in th:
            rows.append(dict(method=m, theta=float(t), score=float(np.mean(hit * ((t < x).astype(float) - (t < y).astype(float))))))
    pd.DataFrame(rows).to_csv(RES / "murphy.csv", index=False)


if __name__ == "__main__":
    for f in (base_accuracy, coherence, budget, conditional, tests, rv_intervals, murphy):
        f(); print(f.__name__, "done", flush=True)
