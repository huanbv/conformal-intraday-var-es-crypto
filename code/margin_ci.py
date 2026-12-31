"""Sampling uncertainty and stability of the extra collateral of margin.py (VaR margins at the 1% level).

  extra collateral   the margin of a method is multiplied by the constant at which it reaches the uncovered loss of the reference;
                     its mean is then divided by the mean margin of the reference, less one, and averaged over assets (extra_ref of margin.py)
  interval           95% percentile interval, circular block bootstrap of calendar weeks, blocks of 4 weeks, 2,000 replications, seed 2026;
                     the same weeks are drawn for every asset and method, so dependence across assets and methods is kept
  by year            the same quantity computed separately on each test year
The constant is found on a grid of step 0.01 with linear interpolation; the full-sample value is compared with margin.csv.

    python margin_ci.py       # reads risk_01_<h>.parquet; writes margin_ci.csv
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from margin import SPEC, OUT, R

REF, B, BLOCK, SEED = "aci_ps", 2000, 4, 2026
VAR = {k: c for k, (kind, c) in SPEC.items() if kind == "v"}
GRID = np.round(np.arange(0.50, 2.501, 0.01), 2)


def solve(curve, target):
    """curve: uncovered loss on GRID (decreasing); first crossing of target, linear interpolation."""
    target = np.asarray(target); j = np.argmax(curve <= target[..., None], axis=-1)
    if np.any(j == 0): raise ValueError("grid too narrow")
    if np.any(curve[..., -1] > target): raise ValueError("grid too narrow")
    a, b = np.take_along_axis(curve, (j - 1)[..., None], -1)[..., 0], np.take_along_axis(curve, j[..., None], -1)[..., 0]
    return GRID[j - 1] + 0.01 * (a - target) / (a - b) - 1


def run(h):
    d = pq.read_table(R.RES / f"risk_01_{h}.parquet", columns=["asset", "time", "ret"] + [f"v|{c}" for c in VAR.values()]
                      + [f"e|{c}" for k, (kind, c) in SPEC.items() if kind == "e"]).to_pandas()
    d = d[np.isfinite(d.drop(columns=["asset", "time"])).all(axis=1)]          # the same origins as in margin.py
    t = pd.DatetimeIndex(d.time); week = ((t - t.min().floor("D")).days // 7).to_numpy(); nw = week.max() + 1; year = t.year.to_numpy()
    assets = sorted(d.asset.unique()); loss = -d.ret.to_numpy(float); aid = d.asset.map({a: i for i, a in enumerate(assets)}).to_numpy(int)
    ys = np.unique(year); cell = aid * nw + week; ycell = aid * len(ys) + np.searchsorted(ys, year); A = len(assets)
    ref = d[f"v|{VAR[REF]}"].to_numpy(float); ur = np.maximum(loss - ref, 0)
    U = np.bincount(cell, ur, A * nw).reshape(A, nw); UY = np.bincount(ycell, ur, A * len(ys)).reshape(A, -1)
    rng = np.random.default_rng(SEED); st = rng.integers(0, nw, (B, int(np.ceil(nw / BLOCK))))
    idx = ((st[..., None] + np.arange(BLOCK)) % nw).reshape(B, -1)[:, :nw]
    W = np.stack([np.bincount(i, minlength=nw) for i in idx]).astype(float)                       # replications x weeks
    mr = np.bincount(cell, ref, A * nw).reshape(A, nw); yr = np.bincount(ycell, ref, A * len(ys)).reshape(A, -1)
    rows = []
    for k, c in VAR.items():
        if k == REF: continue
        m = d[f"v|{c}"].to_numpy(float); C = np.empty((A, nw, len(GRID))); CY = np.empty((A, len(ys), len(GRID)))
        q = np.flatnonzero(loss > GRID[0] * m); lq, mq, cq, yq = loss[q], m[q], cell[q], ycell[q]          # only these can exceed any scaled margin
        for g, s in enumerate(GRID):
            u = np.maximum(lq - s * mq, 0); C[:, :, g] = np.bincount(cq, u, A * nw).reshape(A, nw); CY[:, :, g] = np.bincount(yq, u, A * len(ys)).reshape(A, -1)
        mw = np.bincount(cell, m, A * nw).reshape(A, nw); my = np.bincount(ycell, m, A * len(ys)).reshape(A, -1)
        rel = lambda z, a, b: (1 + z) * a / b - 1                                                 # mean margin after scaling, relative to the reference
        full = rel(solve(C.sum(1), U.sum(1)), mw.sum(1), mr.sum(1)); by = rel(solve(CY, UY), my, yr).mean(0)
        boot = np.stack([rel(solve(W @ C[a], W @ U[a]), W @ mw[a], W @ mr[a]) for a in range(A)]).mean(0)
        rows.append(dict(h=h, method=k, extra_ref=full.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975), weeks=nw, **{f"y{y}": v for y, v in zip(ys, by)}))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: o = pd.DataFrame([r for x in ex.map(run, R.HORIZONS) for r in x])
    a = pd.read_csv(R.ROOT / "results" / "margin.csv").groupby(["h", "method"]).extra_ref.mean()
    o["check"] = [r.extra_ref - a[(r.h, r.method)] for r in o.itertuples()]
    o.to_csv(OUT / "margin_ci.csv", index=False); print(o.round(4).to_string())
