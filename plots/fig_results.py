"""Result figures of the IJF manuscript, drawn only from results/*.csv. A figure is skipped while its data are missing, and the manuscript then shows a marked placeholder.

    python fig_results.py [results_dir]
"""
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("IJF_FIG_OUT", HERE / "figures")); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})
# fixed entity colours and markers: identity survives print and colour-vision deficiency through the marker
STYLE = {"aci_ps": ("#2f6f9f", "o"), "aci_ds": ("#d0702a", "^"), "mondrian": ("#1f9e78", "s"), "HS": ("#b5403a", "D"), "GARCH-FHS": ("#7a5bb5", "P"), "rolling": ("#9a8f1f", "v"), "QR-LGBM": ("#d0559f", "X"), "FZ-GAS": ("#3a3a3a", "*")}
NAME = {"aci_ps": "Phase split", "mondrian": "Mondrian", "aci_ds": "ACI, horizon-scaled rate", "rolling": "Rolling", "HS": "Historical simulation", "GARCH-FHS": "GARCH-FHS", "QR-LGBM": "Direct quantile", "FZ-GAS": "FZ-GAS"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=int(os.environ.get("IJF_DPI", 300)), facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("saved", name)


def murphy():
    f = RES / "murphy.csv"
    if not f.exists(): return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(120 / 25.4, 75 / 25.4))
    for m, g in d.groupby("method"):
        c, k = STYLE[m]
        ax.plot(g.theta, g.score, color=c, lw=1.1, marker=k, ms=3.5, markevery=8, label=NAME[m])
    ax.set_xlabel("Threshold (return, %)"); ax.set_ylabel("Mean elementary score")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "murphy")


def hit_year(a=0.05, h=60):
    f = RES / "risk_summary.csv"
    if not f.exists(): return
    s = pd.read_csv(f)
    s = s[(s.alpha == a) & (s.h == h) & s.base.isin(["lgb", "none"]) & s.method.isin(STYLE)]
    cols = [c for c in s.columns if c.startswith("hit_20")]
    if not len(s) or not cols: return
    x = s.groupby("method")[cols].mean() * 100
    yrs = [int(c[-4:]) for c in cols]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 75 / 25.4))
    ax.axhline(a * 100, color="#262626", lw=0.7, ls=":")
    for m in x.index:
        c, k = STYLE[m]
        ax.plot(yrs, x.loc[m], color=c, lw=1.1, marker=k, ms=4.5, label=NAME[m])
    ax.set_xticks(yrs); ax.set_xlabel("Test year"); ax.set_ylabel("Breach rate (%)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "hityear")


def cond(a=0.05, h=60):
    f = RES / "conditional.csv"
    if not f.exists(): return
    c = pd.read_csv(f)
    c = c[(c.alpha == a) & (c.h == h) & c.method.isin(["aci_ps", "mondrian", "HS", "GARCH-FHS"])]
    groups = ["low", "middle", "high", "weekday", "weekend", "crisis"]
    labels = ["Low", "Middle", "High", "Weekday", "Weekend", "Crisis weeks"]
    if not len(c): return
    fig, ax = plt.subplots(figsize=(120 / 25.4, 75 / 25.4))
    ax.axhline(a * 100, color="#262626", lw=0.7, ls=":")
    ms = [m for m in STYLE if m in set(c.method)]
    for i, m in enumerate(ms):
        g = c[c.method == m].set_index("group").reindex(groups)
        col, k = STYLE[m]
        ax.plot(np.arange(len(groups)) + (i - (len(ms) - 1) / 2) * 0.13, g.hit * 100, ls="none", color=col, marker=k, ms=5, label=NAME[m])
    ax.set_xticks(range(len(groups)), labels); ax.set_ylabel("Breach rate (%)"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "cond")


if __name__ == "__main__":
    murphy(); hit_year(); cond()
