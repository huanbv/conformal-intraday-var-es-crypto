"""Figures of the IJF manuscript that do not depend on test results: method schematics, and data figures computed from data/dataset_5m.parquet.
Output: manuscript/figures/<name>.png (300 dpi) and .pdf.

    python build_figures.py [names]
"""
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get("IJF_FIG_OUT", HERE / "figures")); OUT.mkdir(exist_ok=True)
FS = 9
plt.rcParams.update({"font.family": "Times New Roman", "font.size": FS, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})
INK, BLUE, RED, TEAL, GOLD, GRAY = "#262626", "#2f6f9f", "#b5403a", "#2c8a7d", "#c9962c", "#8c8c8c"
FILL = {"blue": "#e4eef5", "red": "#f6e4e2", "teal": "#e0f1ee", "gold": "#f8efda", "gray": "#efefef", "white": "white"}
ASSETS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LTC", "LINK", "DOT"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=int(os.environ.get("IJF_DPI", 300)), facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("saved", name)


def canvas(w, h, xmax=100, ymax=100):
    fig, ax = plt.subplots(figsize=(w / 25.4, h / 25.4))
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, text, color="white", bold=False, fs=FS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=FILL[color], ec=INK, lw=0.7, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", zorder=3, linespacing=1.32)


def arrow(ax, a, b, color=INK, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=color, ls=ls, zorder=1, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def framework():
    fig, ax = canvas(170, 92)
    cols = [(1, "Base forecasts\n(Section 3)", "blue", ["One-minute Binance data,\nten assets, 2021-2026", "Yearly walk-forward refits", "HAR, LightGBM, GRU:\nlog realized variance", "Standardized returns\n$z=r/\\hat{\\sigma}$"]),
            (26.5, "Conformal layer\n(Section 4)", "gold", ["Delayed outcomes:\n3, 12 or 48 origins", "Online VaR calibration:\nrolling, ACI, phase split", "Online ES correction\n(Proposition 2)", "Groups by volatility\nand weekend"]),
            (52, "Risk outputs\n(Section 5)", "teal", ["VaR and ES at\n15, 60 and 240 minutes", "Phase-wise ES\nwithout look-ahead", "Margin at the\n1% VaR or ES", "Margin with a weight\non stressed levels"]),
            (77.5, "Evaluation\n(Section 6)", "red", ["Breach rates, Kupiec,\nChristoffersen, DQ tests", "FZ0 loss, McNeil-Frey,\nDM with Holm, MCS", "Volatility states and\ncrisis weeks", "Collateral, uncovered\nloss, margin calls"])]
    for x, t, c, items in cols:
        box(ax, x, 86, 21.5, 12, t, c, bold=True)
        for i, s in enumerate(items):
            box(ax, x, 66 - i * 21, 21.5, 17, s, "white", fs=8.5)
            if i < 3: arrow(ax, (x + 10.75, 66 - i * 21), (x + 10.75, 66 - (i + 1) * 21 + 17), GRAY)
        arrow(ax, (x + 10.75, 86), (x + 10.75, 83), GRAY)
    for x in (22.5, 48, 73.5): arrow(ax, (x, 92), (x + 4, 92))
    save(fig, "framework")


def delay():
    fig, ax = plt.subplots(figsize=(170 / 25.4, 72 / 25.4))
    d = 3; T = 13
    for t in range(0, T, 1):
        y = T - t
        ax.barh(y, d, left=t, height=0.55, color=[BLUE, TEAL, GOLD][t % d], alpha=0.75)
        ax.text(t - 0.15, y, f"$t={t}$", ha="right", va="center", fontsize=7.5)
        ax.plot([t + d], [y], marker="o", ms=3, color=INK)
    ax.axvline(6, color=RED, lw=0.9, ls="--"); ax.text(6.05, T + 0.72, "origin 6: outcomes of origins up to 3 are known", color=RED, fontsize=8.5, va="bottom")
    ax.set_xlim(-1.2, T + d + 0.5); ax.set_ylim(0.3, T + 1.7); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Origins (five-minute steps); here horizon $h=15$ minutes, so delay $d=3$"); ax.tick_params(width=0.5, length=2)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in (BLUE, TEAL, GOLD)]
    ax.legend(h, ["phase 0", "phase 1", "phase 2"], frameon=False, ncol=3, fontsize=8.5, loc="lower left")
    save(fig, "delay")


def phase():
    fig, ax = canvas(170, 66)
    box(ax, 1, 72, 24, 22, "Forecast origin $t$\nphase $k=t$ mod $d$", "blue")
    box(ax, 33, 72, 28, 22, "Level $a^{(k)}$ and known\nscores give threshold $q_t$", "gold")
    box(ax, 69, 72, 30, 22, "VaR $=q_t\\hat{\\sigma}_t$\nES $=c^{(k)}b_t\\hat{\\sigma}_t$", "teal")
    box(ax, 69, 8, 30, 22, "Outcome of origin $t$\nknown at $t+d$,\nwhich has the same phase", "white")
    box(ax, 33, 8, 28, 22, "Breach $e_t$ and tail\nratio $x_t$ computed", "red")
    box(ax, 1, 8, 24, 22, "Update $a^{(k)}$ and $c^{(k)}$\nof phase $k$ only", "red")
    arrow(ax, (25, 83), (33, 83)); arrow(ax, (61, 83), (69, 83)); arrow(ax, (84, 72), (84, 30), ls="--")
    ax.text(85.5, 51, "wait $d$ origins", va="center", fontsize=8.5)
    arrow(ax, (69, 19), (61, 19)); arrow(ax, (33, 19), (25, 19)); arrow(ax, (13, 30), (13, 72))
    save(fig, "phase")


def walk():
    fig, ax = plt.subplots(figsize=(170 / 25.4, 56 / 25.4))
    rows = [(2023, 2021, 2022), (2024, 2022, 2023), (2025, 2023, 2024), (2026, 2024, 2025)]
    for i, (Y, _, v) in enumerate(rows):
        y = len(rows) - i
        ax.barh(y, v - 2021, left=2021, color=BLUE, alpha=0.85, height=0.55)
        ax.barh(y, 1, left=v, color=GOLD, alpha=0.9, height=0.55)
        ax.barh(y, 0.75 if Y == 2026 else 1, left=Y, color=RED, alpha=0.85, height=0.55)
        ax.text(2020.95, y, f"Test {Y}", ha="right", va="center", fontsize=8.5)
    ax.axvline(2026.75, color=INK, lw=0.7, ls="--"); ax.text(2026.78, 4.45, "end of data\n(30 Sep 2026)", fontsize=8, va="top")
    ax.set_xlim(2020.2, 2027.4); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xticks(range(2021, 2027)); ax.tick_params(width=0.5, length=2)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in (BLUE, GOLD, RED)], ["Training", "Early stopping and burn-in", "Test"], frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, 1.16))
    save(fig, "walkforward")


def coherent():
    """Illustration of the rearrangement with made-up numbers, labelled as such in the caption."""
    fig, ax = plt.subplots(figsize=(110 / 25.4, 56 / 25.4))
    h = np.array([15, 60, 240]); raw = np.array([1.0, 0.8, 1.9]); so = np.sort(raw)
    ax.plot(h, raw, "o--", color=RED, lw=1, ms=4, label="Calibrated separately")
    ax.plot(h, so, "s-", color=BLUE, lw=1, ms=4, label="After rearrangement")
    ax.set_xscale("log"); ax.set_xticks(h, h); ax.minorticks_off(); ax.set_xlabel("Horizon (minutes)"); ax.set_ylabel("VaR (illustrative units)"); ax.legend(frameon=False, fontsize=8.5); ax.tick_params(width=0.5, length=2)
    save(fig, "coherent")


def budget():
    fig, ax = canvas(170, 50)
    box(ax, 1, 25, 19, 50, "VaR forecast\n$v_t$ at origin $t$", "teal")
    box(ax, 27, 25, 21, 50, "Position\n$w_t=\\min(B/v_t,\\,1)$", "gold")
    box(ax, 55, 25, 19, 50, "Return over the\nnext $h$ minutes", "blue")
    box(ax, 81, 25, 18, 50, "Breach of the\nbudget, loss,\nturnover, cost", "red")
    for a, b in ((20, 27), (48, 55), (74, 81)): arrow(ax, (a, 50), (b, 50))
    save(fig, "budget")


def load(cols):
    return pd.read_parquet(ROOT / "data" / "dataset_5m.parquet", columns=["time", "asset_id"] + cols)


def tails():
    d = load(["ret60", "ret15", "ret240"])
    rows = []
    for a in range(10):
        x = d[d.asset_id == a]
        for h in (15, 60, 240):
            r = x[f"ret{h}"].dropna().to_numpy()
            rows.append(dict(asset=ASSETS[a], h=h, sd=r.std(), q05=np.quantile(r, 0.05), q01=np.quantile(r, 0.01), kurt=((r - r.mean()) ** 4).mean() / r.var() ** 2, minr=r.min()))
    t = pd.DataFrame(rows); t.to_csv(OUT / "tails.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(170 / 25.4, 64 / 25.4))
    w = 0.27
    for k, (h, c) in enumerate(zip((15, 60, 240), (BLUE, TEAL, RED))):
        x = t[t.h == h]
        a.bar(np.arange(10) + (k - 1) * w, -x.q01, w, color=c, alpha=0.85, label=f"$h={h}$")
        b.bar(np.arange(10) + (k - 1) * w, x["kurt"], w, color=c, alpha=0.85)
    a.set_xticks(range(10), ASSETS, rotation=45); b.set_xticks(range(10), ASSETS, rotation=45); b.set_yscale("log")
    a.set_ylabel("Unconditional 1% loss quantile (%)"); b.set_ylabel("Kurtosis (log scale)"); a.legend(frameon=False, fontsize=8.5)
    for ax in (a, b): ax.tick_params(width=0.5, length=2)
    fig.subplots_adjust(wspace=0.25, bottom=0.17)
    save(fig, "tails")


def events():
    d = load(["lrv60"])
    wide = d.pivot(index="time", columns="asset_id", values="lrv60").mean(axis=1)
    day = wide.resample("1D").mean().dropna()
    # up to five non-overlapping peak weeks chosen from the data
    roll = day.rolling(7).mean().dropna()
    roll_all = roll; roll = roll[roll.index >= pd.Timestamp("2023-01-08", tz="UTC")]    # crisis windows inside the test years only
    picks, used = [], np.zeros(len(roll), bool)
    idx = roll.index
    for i in np.argsort(-roll.to_numpy()):
        if used[i]: continue
        picks.append(idx[i]); used[np.abs((idx - idx[i]).days) < 30] = True
        if len(picks) == 5: break
    pd.DataFrame({"week_end": picks, "mean_lrv60": [roll[p] for p in picks]}).to_csv(OUT / "events.csv", index=False)
    fig, ax = plt.subplots(figsize=(170 / 25.4, 60 / 25.4))
    ax.plot(day.index, day, lw=0.5, color=GRAY); ax.plot(roll_all.index, roll_all, lw=1, color=BLUE, label="7-day mean")
    for p in picks:
        ax.axvspan(p - pd.Timedelta(days=6), p + pd.Timedelta(days=1), color=RED, alpha=0.25)
        ax.text(p, roll_all.max() + 0.25, p.strftime("%b %Y"), rotation=90, fontsize=7.5, ha="center", va="bottom", color=RED)
    ax.axvspan(day.index.min(), pd.Timestamp("2023-01-01", tz="UTC"), color=FILL["gold"], zorder=0)
    ax.text(pd.Timestamp("2022-01-01", tz="UTC"), day.min(), "before first test year", ha="center", fontsize=8)
    ax.set_ylabel("Mean log realized variance, ten assets"); ax.set_ylim(top=roll_all.max() + 1.7); ax.tick_params(width=0.5, length=2); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "events")
    print(picks)


def hitacf():
    """Why overlapping returns matter: autocorrelation of squared returns at origins, a horizon apart or closer."""
    d = load(["ret60", "ret240", "ret15"])
    x = d[d.asset_id == 0].sort_values("time")
    fig, ax = plt.subplots(figsize=(130 / 25.4, 58 / 25.4))
    for h, c in ((15, BLUE), (60, TEAL), (240, RED)):
        r = x[f"ret{h}"].dropna().to_numpy()
        lags = np.arange(1, 97)
        ac = [np.corrcoef(r[:-k], r[k:])[0, 1] for k in lags]
        ax.plot(lags * 5, ac, color=c, lw=1, label=f"$h={h}$ min")
        ax.axvline(h, color=c, lw=0.5, ls=":")
    ax.set_xlabel("Lag between origins (minutes)"); ax.set_ylabel("Autocorrelation of returns (BTC)"); ax.legend(frameon=False, fontsize=8.5); ax.tick_params(width=0.5, length=2); ax.set_xscale("log")
    save(fig, "overlap")


FIGS = dict(framework=framework, delay=delay, phase=phase, walkforward=walk, coherent=coherent, budget=budget, tails=tails, events=events, overlap=hitacf)
if __name__ == "__main__":
    for n in sys.argv[1:] or FIGS:
        FIGS[n]()
