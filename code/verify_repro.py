"""Recomputes one asset from the base forecasts with the current risk.py and compares it with the saved origin-level file, column by column. The conformal layer has no random element, so the differences should be at the level of float32 rounding.

    python verify_repro.py
"""
import json
import numpy as np
import pandas as pd
import risk as R


def main(asset="BTCUSDT", h=60, a=0.05):
    d = R.load(h, (2023, 2024, 2025, 2026))
    g = d[d.asset == asset].reset_index(drop=True)
    tuned = json.load(open(R.RES / "tuned.json"))[str(a)]
    _, res, _ = R.run_one((asset, g, h, a, tuned, None))
    x = pd.read_parquet(R.RES / f"risk_{int(a * 100):02d}_{h}.parquet")
    x = x[x.asset == asset]
    te = (g.split == "test").to_numpy()
    worst = 0.0
    for (base, m), (v, e) in res.items():
        if base not in ("lgb", "none"): continue
        for col, val in ((f"v|{base}|{m}", v), (f"e|{base}|{m}", e)):
            dif = np.abs(val[te].astype(np.float32) - x[col].to_numpy(np.float32))
            worst = max(worst, float(np.nanmax(dif)))
            if np.nanmax(dif) > 1e-3: print("DIFF", col, float(np.nanmax(dif)))
    print(f"columns compared {2 * len([k for k in res if k[0] in ('lgb', 'none')])}; largest difference {worst:.2e}")
    print("VERIFYDONE")


if __name__ == "__main__":
    main()
