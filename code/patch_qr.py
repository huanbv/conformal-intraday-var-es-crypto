"""Applies the VaR floor of the direct quantile benchmark to existing results without recomputing the conformal methods, then refreshes the evaluations that read that benchmark.
Same result as `risk.py run` followed by `analyze.py` with the current risk.py, which takes about five hours.

    python patch_qr.py
"""
import itertools, os
import numpy as np
import pandas as pd
import risk as R
import analyze as A

YEARS = (2023, 2024, 2025, 2026)
M = "QR-LGBM"


def main():
    S = pd.read_csv(R.RES / "risk_summary.csv")
    rows, report = [], []
    for h, a in itertools.product(R.HORIZONS, R.LEVELS):
        d = R.load(h, YEARS)
        f = R.RES / f"risk_{int(a * 100):02d}_{h}.parquet"
        x = pd.read_parquet(f)
        for asset, g in d.groupby("asset", observed=True):
            g = g.reset_index(drop=True)
            r = g.ret.to_numpy(float)
            v, e = R.qr_benchmark(g, r, a)
            rows.append(R.evaluate(g, v, e, h, a, dict(h=h, alpha=a, asset=asset, base="none", method=M)))
            te = (g.split == "test").to_numpy()
            k = (x.asset == asset).to_numpy()
            assert k.sum() == te.sum() and (x.time[k].to_numpy() == g.time[te].to_numpy()).all()
            old = x.loc[k, f"v|none|{M}"].to_numpy(float)
            report.append(dict(h=h, alpha=a, asset=asset, floor=float(v[te].min()), share_floored=float((v[te] == v[te].min()).mean()), share_changed=float((np.abs(old - v[te]) > 1e-3).mean())))
            x.loc[k, f"v|none|{M}"] = v[te].astype(np.float32)
            x.loc[k, f"e|none|{M}"] = e[te].astype(np.float32)
        x.to_parquet(str(f) + ".tmp", index=False); os.replace(str(f) + ".tmp", f)
        print(f"h={h} alpha={a} done", flush=True)
    S = pd.concat([S[S.method != M], pd.DataFrame(rows)], ignore_index=True)
    S.to_csv(R.RES / "risk_summary.csv", index=False)
    pd.DataFrame(report).to_csv(R.RES / "qr_floor.csv", index=False)
    for fn in (A.coherence, A.budget, A.conditional, A.murphy, A.tests):
        fn(); print(fn.__name__, "done", flush=True)
    print("ALLDONE")


if __name__ == "__main__":
    main()
