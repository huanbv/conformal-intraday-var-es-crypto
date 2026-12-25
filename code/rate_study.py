"""Controlled comparison on the test years, with no selection: ACI, delay-scaled and phase-split methods at the same rate per origin, and the sensitivity of every online method to its rate.
A delay-scaled rate g/(d+1) and a phase-wise rate g updated once in d origins correspond to g/(d+1) and g/d per origin. Rates are matched on these values.

    python rate_study.py      # writes results/rate_study.csv and results/rate_dm.csv
"""
import itertools, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import conformal as C
import risk as R
import analyze as A

YEARS = (2023, 2024, 2025, 2026)
RHO = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3)


def conv(m, rho, d):
    return {"aci": rho, "aci_ds": rho * (d + 1), "aci_ps": rho * d, "pid": rho}[m]


def one(args):
    asset, g, h, a = args
    d = h // 5; start = R.N_BUF + d + 1
    r = g.ret.to_numpy(float); sig = np.sqrt(h * np.exp(g.lgb.to_numpy(float))); s = -r / sig
    te = (g.split == "test").to_numpy()
    rows, diffs = [], {}
    for rho in RHO:
        loss = {}
        for m in ("aci", "aci_ds", "aci_ps", "pid"):
            q, es, _, cap = C.run_method(m, s, d, a, R.N_BUF, start, conv(m, rho, d))
            v, e = q * sig, es * sig
            ok = te & np.isfinite(v) & np.isfinite(e)
            u = r + v
            f0, pb = np.full(len(r), np.nan), np.full(len(r), np.nan)
            f0[ok] = R.fz0(r[ok], v[ok], e[ok], a); pb[ok] = np.maximum(a * u[ok], (a - 1) * u[ok])
            loss[m] = (f0[te], pb[te])
            rows.append(dict(h=h, alpha=a, asset=asset, method=m, rho=rho, n=int(ok.sum()), hit=float((r[ok] < -v[ok]).mean()), var_mean=float(v[ok].mean()), es_ratio=float(np.mean(-r[ok][r[ok] < -v[ok]] / e[ok][r[ok] < -v[ok]])),
                             fz0=float(np.nanmean(f0)), pinball=float(np.nanmean(pb)), capped=float(cap[te].mean())))
        for m in ("aci_ds", "aci_ps"):
            diffs[(m, rho)] = ((loss[m][0] - loss["aci"][0]).astype(np.float32), (loss[m][1] - loss["aci"][1]).astype(np.float32))
    return rows, g.time[te].to_numpy(), diffs


def main():
    rows, dm = [], []
    for h, a in itertools.product(R.HORIZONS, R.LEVELS):
        d = R.load(h, YEARS)
        jobs = [(k, x[["time", "split", "ret", "lgb"]].reset_index(drop=True), h, a) for k, x in d.groupby("asset", observed=True)]
        with ProcessPoolExecutor(int(os.environ.get("RISK_WORKERS", 8))) as ex:
            out = list(ex.map(one, jobs))
        for rw, _, _ in out: rows += rw
        for m, rho in itertools.product(("aci_ds", "aci_ps"), RHO):
            for i, loss in enumerate(("fz0", "pinball")):
                x = pd.concat([pd.Series(df[(m, rho)][i], index=tm) for _, tm, df in out]).dropna()
                x = x.groupby(level=0).mean().sort_index()
                ts = A.nw_t(x.to_numpy(float), h // 5 + 12)
                dm.append(dict(h=h, alpha=a, method=m, rho=rho, loss=loss, mean_diff=float(x.mean()), t=float(ts)))
        pd.DataFrame(rows).to_csv(R.RES / "rate_study.csv", index=False)
        pd.DataFrame(dm).to_csv(R.RES / "rate_dm.csv", index=False)
        print(f"rate study h={h} alpha={a}", flush=True)
    print("RATEDONE", flush=True)


if __name__ == "__main__":
    main()
