"""Checks of the margin comparison and of the backtests, added after all other results were known (Appendix C; Section S6 of the online supplement).

garch    GARCH-FHS refitted every month on the previous 365 days, and GARCH volatility calibrated by phase split at the rate selected on 2022 -> risk_garch_checks_<h>.parquet
summary  margin_checks_garch.csv    extra collateral and crisis-week loss of the two GARCH variants
         margin_checks_weeks.csv    uncovered loss in the crisis weeks at equal mean collateral: five weeks, leaving out one week at a time, the ten most volatile weeks, and five weeks without the minimum distance of 30 days
         margin_checks_frozen.csv   multiplier that matches the uncovered loss of phase split in one year, applied to the next year (2024 to 2026)
         margin_checks_simple.csv   extra collateral with simple instead of log returns
         backtest_phases.csv        Kupiec test on every non-overlapping phase of origins

    python margin_checks.py garch      # about ten minutes; needs the one-minute data
    python margin_checks.py summary    # about one minute; reads risk_<level>_<h>.parquet of risk.py
"""
import json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy import stats
from scipy.optimize import brentq
import conformal as C
import risk as R

RISK = Path(os.environ.get("RISK_FILES", R.RES))          # folder of the origin-level files
DAY = pd.Timedelta(days=1); A = 0.01
COL = {"HS": "none|HS", "EWMA-N": "none|EWMA-N", "GARCH-FHS": "none|GARCH-FHS", "FZ-GAS": "none|FZ-GAS", "QR-LGBM": "none|QR-LGBM", "rolling": "lgb|rolling", "pid": "lgb|pid", "aci_ps": "lgb|aci_ps"}
NEW = ["GARCH-FHS monthly", "GARCH + phase split"]
REF = "aci_ps"


@njit(cache=True)
def variance(r, o, a, b, h0):
    h = np.empty(len(r)); h[0] = h0
    for i in range(1, len(r)): h[i] = o + a * r[i - 1] ** 2 + b * h[i - 1]
    return h


def fit(tr):
    """Best likelihood over the default start and three others; the default start alone sometimes stops early."""
    from arch import arch_model
    am = arch_model(10 * tr, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False); v = float((10 * tr).var()); best = None
    for x0 in (None, [0.02 * v, 0.05, 0.93, 4.0], [0.05 * v, 0.10, 0.85, 4.0], [0.005 * v, 0.03, 0.965, 5.0]):
        f = am.fit(disp="off", show_warning=False, starting_values=None if x0 is None else np.array(x0))
        if f.convergence_flag == 0 and (best is None or f.loglikelihood > best.loglikelihood): best = f
        if x0 is None and best is not None: break
    assert best is not None, "no start converged"
    return best.params["omega"] / 100, best.params["alpha[1]"], best.params["beta[1]"]


def garch_asset(asset):
    warnings.filterwarnings("ignore")
    r5 = R.ret5(asset); gamma = json.load(open(R.RES / "tuned.json"))[str(A)]["aci_ps"]; S = {}
    for h in R.HORIZONS:
        g = R.load(h, (2023, 2024, 2025, 2026)); g = g[g.asset == asset].reset_index(drop=True)
        S[h] = dict(g=g, t=pd.DatetimeIndex(g.time), sig=np.full(len(g), np.nan), var=np.full(len(g), np.nan))

    def segment(y0, y1, y2, monthly):
        tr = r5[(r5.index >= y0) & (r5.index < y1)].dropna(); o, a, b = fit(tr)
        cur = r5[(r5.index >= y0) & (r5.index < y2)].fillna(0.0); rr = cur.to_numpy(); n0 = int((cur.index < y1).sum()); cs = np.concatenate([[0.0], np.cumsum(rr)])
        first = o + a * rr ** 2 + b * variance(rr, o, a, b, np.var(tr))
        for h, s in S.items():
            m = (s["t"] >= y1) & (s["t"] < y2)
            if not m.any(): continue
            k = h // 5; f = first.copy(); agg = np.zeros(len(f))
            for _ in range(k): agg += f; f = o + (a + b) * f
            vol = np.sqrt(pd.Series(agg, index=cur.index).reindex(s["t"][m]).ffill().to_numpy())
            if monthly:
                e = np.arange(n0 // 10, n0 - k); z = -(cs[e + k + 1] - cs[e + 1]) / np.sqrt(agg[e]); s["var"][m] = np.quantile(z, 1 - A) * vol
            else: s["sig"][m] = vol
    ts = lambda x: pd.Timestamp(x, tz="UTC")
    for Y in range(2022, 2027): segment(ts(f"{Y - 1}-01-01"), ts(f"{Y}-01-01"), ts(f"{Y + 1}-01-01"), False)
    for m in pd.date_range("2023-01-01", "2026-09-01", freq="MS", tz="UTC"): segment(m - 365 * DAY, m, m + pd.offsets.MonthBegin(1), True)
    out = {}
    for h, s in S.items():
        d = h // 5; te = (s["g"].split == "test").to_numpy(); score = -s["g"].ret.to_numpy(float) / s["sig"]
        q = C.run_method("aci_ps", score, d, A, R.N_BUF, R.N_BUF + d + 1, gamma)[0] * s["sig"]
        out[h] = pd.DataFrame({"asset": asset, "time": s["g"].time[te], "v|" + NEW[0]: s["var"][te], "v|" + NEW[1]: q[te]})
        assert out[h].notna().all().all(), (asset, h)
    return out


def weeks(n, gap=30):
    """Last days of the n weeks of seven full days with the highest mean lagged log realized variance across assets, at least gap days apart. n = 5 and gap = 30 give data/events.csv; gap = 7 only excludes overlap."""
    d = pd.concat([pd.read_parquet(R.RES / f"wf_{Y}_60.parquet", columns=["time", "split", "lrv_h"]).query("split == 'test'") for Y in (2023, 2024, 2025, 2026)])
    x = d.groupby(pd.DatetimeIndex(d.time).floor("D")).lrv_h.mean().rolling(7).mean().dropna().sort_values(ascending=False); out = []
    for t in x.index:
        if all(abs(t - u) >= gap * DAY for u in out): out.append(t)
        if len(out) == n: return out


def unc(loss, m): return 100 * np.maximum(loss - m, 0)


def match(loss, m, target): return brentq(lambda c: unc(loss, c * m).mean() - target, 0.02, 50)


def summary_h(h):
    d = pd.read_parquet(RISK / f"risk_01_{h}.parquet", columns=["asset", "time", "ret"] + ["v|" + c for c in COL.values()]).rename(columns={"v|" + c: k for k, c in COL.items()})
    d["asset"] = d.asset.astype(str); g2 = pd.read_parquet(RISK / f"risk_garch_checks_{h}.parquet").rename(columns={"v|" + k: k for k in NEW}); n = len(d)
    d = d.merge(g2, on=["asset", "time"]); assert len(d) == n
    five = list(pd.to_datetime(pd.read_csv(R.ROOT / "data" / "events.csv").iloc[:, 0], utc=True)); ten = weeks(10)
    ga, wk, fr, si = [], [], [], []
    for asset, g in d.groupby("asset"):
        g = g.sort_values("time"); t = pd.DatetimeIndex(g.time); loss = -g.ret.to_numpy(float); M = {k: g[k].to_numpy(float) for k in [*COL, *NEW]}
        ok = np.all([np.isfinite(x) for x in M.values()], axis=0); t, loss = t[ok], loss[ok]; M = {k: x[ok] for k, x in M.items()}; Y = np.asarray(t.year)
        W = lambda ends: np.any([np.asarray((t >= e - 6 * DAY) & (t < e + DAY)) for e in ends], axis=0)
        masks = {"five": W(five), "ten": W(ten), "five_gap7": W(weeks(5, 7)), **{f"without_{e:%Y-%m-%d}": W([x for x in five if x != e]) for e in five}}
        ref = M[REF]; simple = lambda x: 100 * (1 - np.exp(-x / 100))
        for k, m in M.items():
            eq = unc(loss, m * ref.mean() / m.mean()); c = match(loss, m, unc(loss, ref).mean())
            wk.append(dict(h=h, asset=asset, method=k, **{n: eq[x].mean() for n, x in masks.items()}))
            ga.append(dict(h=h, asset=asset, method=k, collateral=m.mean(), exceed=(loss > m).mean(), extra_ref=c * m.mean() / ref.mean() - 1, **{f"exceed_{y}": (loss > m)[Y == y].mean() for y in range(2023, 2027)}))
            ls, ms, rs = simple(loss), simple(m), simple(ref); si.append(dict(h=h, asset=asset, method=k, extra_ref=match(ls, ms, unc(ls, rs).mean()) * ms.mean() / rs.mean() - 1))
            z = np.zeros(4)
            for y in (2024, 2025, 2026):
                p, s = Y == y - 1, Y == y; c = match(loss[p], m[p], unc(loss[p], ref[p]).mean()); z += [c * m[s].sum(), ref[s].sum(), unc(loss[s], c * m[s]).sum(), unc(loss[s], ref[s]).sum()]
            fr.append(dict(h=h, asset=asset, method=k, collateral=z[0] / z[1] - 1, uncovered=z[2] / z[3] - 1))
    return ga, wk, fr, si


def phases(job):
    h, a = job; d = h // 5; f = RISK / f"risk_{int(a * 100):02d}_{h}.parquet"; import pyarrow.parquet as pq
    cols = [c for c in pq.ParquetFile(f).schema.names if c.startswith("v|")]; q = pd.read_parquet(f, columns=["asset", "time", "ret"] + cols); rows = []
    for c in cols:
        n = np.zeros(d, int)
        for _, g in q[["asset", "time", "ret", c]].dropna().groupby("asset", observed=True):
            g = g.sort_values("time"); hit = -g.ret.to_numpy(float) > g[c].to_numpy(float)
            n += [int(R.kupiec(hit[i::d], a) > 0.05) for i in range(d)]
        _, base, m = c.split("|"); rows.append(dict(h=h, alpha=a, base=base, method=m, first=n[0], median=np.median(n), low=n.min(), high=n.max()))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "garch":
        assets = sorted(pd.read_csv(R.RES / "margin.csv").asset.unique())
        with ProcessPoolExecutor(int(os.environ.get("RISK_WORKERS", 5))) as ex: out = list(ex.map(garch_asset, assets))
        for h in R.HORIZONS: pd.concat([o[h] for o in out], ignore_index=True).to_parquet(RISK / f"risk_garch_checks_{h}.parquet", index=False)
    else:
        assert set(weeks(5)) == set(pd.to_datetime(pd.read_csv(R.ROOT / "data" / "events.csv").iloc[:, 0], utc=True))
        with ProcessPoolExecutor(3) as ex:
            S = list(ex.map(summary_h, R.HORIZONS)); P = list(ex.map(phases, [(h, a) for h in R.HORIZONS for a in R.LEVELS]))
        for i, n in enumerate(("garch", "weeks", "frozen", "simple")): pd.DataFrame([r for s in S for r in s[i]]).to_csv(R.RES / f"margin_checks_{n}.csv", index=False)
        pd.DataFrame([r for p in P for r in p]).to_csv(R.RES / "backtest_phases.csv", index=False)
    print("CHECKS DONE")
