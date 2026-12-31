"""Margin adequacy: a unit long position is opened at every origin, margined at the 1% VaR or ES of a method, and closed out after h minutes.

The design was fixed before any of these numbers were computed. For each asset, method and horizon:
  collateral   mean margin, % of notional
  exceed       share of origins at which the loss exceeds the margin
  uncovered    mean loss above the margin, max(loss - margin, 0), in basis points of notional, averaged over all origins
  call99       99th percentile of the increase of the margin over 24 hours, % of notional (procyclicality)
Two ex post comparisons remove differences in the average level of the margin:
  unc_equal    uncovered loss after scaling the margin of the method to the mean margin of the reference
  extra        proportional change of the method's own margin needed to reach the uncovered loss of the reference
  extra_ref    the mean margin after that change relative to the mean margin of the reference, less one: the extra collateral reported in the article
Daily means of the cross-asset uncovered loss at equal collateral are compared with a Diebold-Mariano test (Newey-West, 10 daily lags) and the Holm adjustment within a horizon.

    python margin.py          # reads risk_01_<h>.parquet; writes margin.csv and margin_dm.csv
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from scipy.optimize import brentq
import risk as R
from analyze import nw_t, holm

OUT = Path(os.environ.get("MARGIN_OUT", R.RES))
EVENTS = Path(os.environ.get("MARGIN_EVENTS", R.ROOT / "data" / "events.csv"))
SPEC = {  # label: (kind, column)
    "HS": ("v", "none|HS"), "EWMA-N": ("v", "none|EWMA-N"), "GARCH-FHS": ("v", "none|GARCH-FHS"), "FZ-GAS": ("v", "none|FZ-GAS"), "QR-LGBM": ("v", "none|QR-LGBM"),
    "rolling": ("v", "lgb|rolling"), "aci": ("v", "lgb|aci"), "aci_ps": ("v", "lgb|aci_ps"), "pid": ("v", "lgb|pid"),
    "HS ES": ("e", "none|HS"), "GARCH-FHS ES": ("e", "none|GARCH-FHS"), "FZ-GAS ES": ("e", "none|FZ-GAS"), "aci_ps ES": ("e", "lgb|aci_ps"), "aci_ps_escal ES": ("e", "lgb|aci_ps_escal")}
REF = {"v": "aci_ps", "e": "aci_ps_escal ES"}


def unc(loss, m):
    return 100 * np.maximum(loss - m, 0)          # % -> basis points


def one(h):
    f = R.RES / f"risk_01_{h}.parquet"
    d = pq.read_table(f, columns=["asset", "time", "ret"] + [f"{k}|{c}" for k, c in SPEC.values()]).to_pandas()
    ends = pd.to_datetime(pd.read_csv(EVENTS).iloc[:, 0], utc=True)
    rows, daily = [], []
    for asset, g in d.groupby("asset", observed=True):
        g = g.sort_values("time").reset_index(drop=True)
        t = pd.DatetimeIndex(g.time); loss = -g.ret.to_numpy(float)
        crisis = np.zeros(len(g), bool)
        for e in ends: crisis |= np.asarray((t >= e - pd.Timedelta(days=6)) & (t < e + pd.Timedelta(days=1)))   # e is the last day of the week and is included
        M = {k: g[f"{kind}|{c}"].to_numpy(float) for k, (kind, c) in SPEC.items()}
        ok = np.all([np.isfinite(x) for x in M.values()], axis=0)
        loss, crisis, t = loss[ok], crisis[ok], t[ok]; M = {k: x[ok] for k, x in M.items()}
        eq = {}
        for k, m in M.items():
            ref = M[REF[SPEC[k][0]]]; u = unc(loss, m); ur = unc(loss, ref)
            eq[k] = unc(loss, m * ref.mean() / m.mean())
            target = ur.mean()
            z = brentq(lambda c: unc(loss, c * m).mean() - target, 0.05, 20)
            s = pd.Series(m, index=t); lag = s.reindex(t - pd.Timedelta(days=1)).to_numpy()
            rows.append(dict(h=h, asset=asset, method=k, n=len(m), collateral=m.mean(), exceed=(loss > m).mean(), uncovered=u.mean(), unc_equal=eq[k].mean(), extra=z - 1, extra_ref=z * m.mean() / ref.mean() - 1,
                             coll_crisis=m[crisis].mean(), exceed_crisis=(loss > m)[crisis].mean(), unc_crisis=u[crisis].mean(), unc_equal_crisis=eq[k][crisis].mean(),
                             crisis_share=u[crisis].sum() / u.sum(), call99=np.nanquantile(m - lag, 0.99), max_unc=u.max() / 100))
        daily.append(pd.DataFrame(eq, index=t).groupby(t.floor("D")).mean())
    D = pd.concat(daily).groupby(level=0).mean(); dm = []
    for kind, ref in REF.items():
        rs = [dict(h=h, reference=ref, method=k, days=len(D), diff_bp=(D[k] - D[ref]).mean(), t=nw_t((D[k] - D[ref]).to_numpy(), 10)) for k in SPEC if SPEC[k][0] == kind and k != ref]
        for r, p in zip(rs, holm([2 * stats.norm.sf(abs(r["t"])) for r in rs])): r["p_holm"] = p
        dm += rs
    return rows, dm


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: out = list(ex.map(one, R.HORIZONS))
    pd.DataFrame([r for a, _ in out for r in a]).to_csv(OUT / "margin.csv", index=False)
    pd.DataFrame([r for _, b in out for r in b]).to_csv(OUT / "margin_dm.csv", index=False)
