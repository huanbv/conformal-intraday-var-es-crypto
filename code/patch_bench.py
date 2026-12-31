"""Replaces GARCH-FHS and FZ-GAS in existing results without recomputing the conformal methods, then refreshes the evaluations that read benchmarks.
Same result as `risk.py run` followed by `analyze.py` with the current risk.py, which takes about five hours; verify_repro.py checks this on one asset.

    python patch_bench.py                # both
    python patch_bench.py GARCH-FHS      # one of them
"""
import itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import risk as R
import analyze as A

YEARS = (2023, 2024, 2025, 2026)
NEW = tuple(sys.argv[1:]) or ("GARCH-FHS", "FZ-GAS")


def one(args):
    g, h, a = args
    d = h // 5
    r5 = R.ret5(g.asset.iloc[0])
    fit = {"GARCH-FHS": lambda: R.garch_fhs(g, h, a, r5), "FZ-GAS": lambda: R.fz_gas(g, d, a)}
    res = {m: fit[m]() for m in NEW}
    rows = [R.evaluate(g, v, e, h, a, dict(h=h, alpha=a, asset=g.asset.iloc[0], base="none", method=m)) for m, (v, e) in res.items()]
    te = (g.split == "test").to_numpy()
    return g.asset.iloc[0], g.time[te].to_numpy(), {m: (v[te].astype(np.float32), e[te].astype(np.float32)) for m, (v, e) in res.items()}, rows


def main():
    S = pd.read_csv(R.RES / "risk_summary.csv")
    rows = []
    for h, a in itertools.product(R.HORIZONS, R.LEVELS):
        d = R.load(h, YEARS)
        keep = ["asset", "time", "split", "ret"]
        jobs = [(g[keep].reset_index(drop=True), h, a) for _, g in d.groupby("asset", observed=True)]
        with ProcessPoolExecutor(int(os.environ.get("RISK_WORKERS", 8))) as ex:
            out = list(ex.map(one, jobs))
        f = R.RES / f"risk_{int(a * 100):02d}_{h}.parquet"
        x = pd.read_parquet(f)
        for asset, times, res, rw in out:
            rows += rw
            k = (x.asset == asset).to_numpy()
            assert (x.time[k].to_numpy() == times).all()
            for m, (v, e) in res.items():
                for col, val in ((f"v|none|{m}", v), (f"e|none|{m}", e)):
                    if col not in x: x[col] = np.nan
                    x.loc[k, col] = val
        x.to_parquet(str(f) + ".tmp", index=False); os.replace(str(f) + ".tmp", f)
        print(f"h={h} alpha={a} done", flush=True)
    S = pd.concat([S[~S.method.isin(NEW)], pd.DataFrame(rows)], ignore_index=True)
    S.to_csv(R.RES / "risk_summary.csv", index=False)
    for fn in (A.coherence, A.budget, A.conditional, A.murphy, A.tests):
        fn(); print(fn.__name__, "done", flush=True)
    print("BENCHDONE", flush=True)


if __name__ == "__main__":
    main()
