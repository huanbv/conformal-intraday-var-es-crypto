"""Two checks on margin.py: the ranking without 10-11 October 2025, and an anti-procyclicality rule that gives a weight of 25% to a stressed level.

The stressed level of an origin is the highest daily mean margin of the same method and asset over the previous 365 days, known before the day of the origin.
It needs history, so the rule is evaluated from January 2024. `unc_scaled` is the uncovered loss of the plain margin scaled up to the mean collateral of the rule.

    python margin_policy.py          # writes margin_crash.csv and margin_buffer.csv
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import brentq
import risk as R
from margin import OUT, SPEC, unc

MS = ["HS", "EWMA-N", "GARCH-FHS", "FZ-GAS", "QR-LGBM", "rolling", "aci_ps", "pid"]


def one(h):
    d = pq.read_table(R.RES / f"risk_01_{h}.parquet", columns=["asset", "time", "ret"] + [f"v|{SPEC[m][1]}" for m in MS]).to_pandas()
    crash, buf = [], []
    for asset, g in d.groupby("asset", observed=True):
        g = g.dropna().sort_values("time"); t = pd.DatetimeIndex(g.time); loss = -g.ret.to_numpy(float); day = t.floor("D")
        M = {m: g[f"v|{SPEC[m][1]}"].to_numpy(float) for m in MS}
        keep = ~np.asarray((t >= pd.Timestamp("2025-10-10", tz="UTC") - pd.Timedelta(minutes=h)) & (t < pd.Timestamp("2025-10-12", tz="UTC")))
        ref = M["aci_ps"][keep]; target = unc(loss[keep], ref).mean()
        late = np.asarray(t >= pd.Timestamp("2024-01-01", tz="UTC"))
        for m, x in M.items():
            k = x[keep]
            z = brentq(lambda c: unc(loss[keep], c * k).mean() - target, 0.05, 20)
            crash.append(dict(h=h, asset=asset, method=m, share_crash=1 - unc(loss[keep], k).sum() / unc(loss, x).sum(), unc_equal=unc(loss[keep], k * ref.mean() / k.mean()).mean(),
                              extra=z - 1, extra_ref=z * k.mean() / ref.mean() - 1))
            dm = pd.Series(x, index=t).groupby(day).mean().asfreq("D")
            st = dm.rolling("365D", min_periods=30).max().shift(1).reindex(day).to_numpy()
            y = np.where(np.isfinite(st), 0.75 * x + 0.25 * np.maximum(st, x), x)
            res = {}
            for lab, z in (("plain", x), ("buffer", y)):
                lag = pd.Series(z, index=t).reindex(t - pd.Timedelta(days=1)).to_numpy()
                res |= {f"coll_{lab}": z[late].mean(), f"exceed_{lab}": (loss > z)[late].mean(), f"unc_{lab}": unc(loss, z)[late].mean(), f"call99_{lab}": np.nanquantile((z - lag)[late], 0.99)}
            sc = x[late] * y[late].mean() / x[late].mean()
            lag = pd.Series(sc, index=t[late]).reindex(t[late] - pd.Timedelta(days=1)).to_numpy()
            buf.append(dict(h=h, asset=asset, method=m, **res, unc_scaled=unc(loss[late], sc).mean(), call99_scaled=np.nanquantile(sc - lag, 0.99)))
    return crash, buf


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: out = list(ex.map(one, R.HORIZONS))
    a = pd.DataFrame([r for x, _ in out for r in x]); b = pd.DataFrame([r for _, x in out for r in x])
    a.to_csv(OUT / "margin_crash.csv", index=False); b.to_csv(OUT / "margin_buffer.csv", index=False)
    pd.set_option("display.width", 250)
    for x in (a, b): print(x.groupby(["h", "method"], sort=False).mean(numeric_only=True).round(4).to_string())
