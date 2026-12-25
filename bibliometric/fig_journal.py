"""Journal-ready versions of the VOSviewer concept map, in color and grayscale.

Uses the layout computed by VOSviewer (vosviewer/concept_layout_map.txt) and redraws it with Times New Roman 9 pt.
Profile ijf: International Journal of Forecasting (Elsevier artwork), 190 mm double-column width, 1000 dpi.
Writes results/figures_ijf/{color,gray}/Fig_concepts_{study,year}_{plain,bar}.*
  _plain  the map only
  _bar    the map with an inset bar chart (lower right) of the share of cryptocurrency studies per component

    python fig_journal.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent
FS = 9  # pt, text inside figures
PROFILES = {"ijf": dict(width_mm=190, height_mm=150, dpi=600, formats=("png", "pdf"))}
STYLES = {
    # node colors: covered component, other concept, the study itself; link colors; year colormap
    "color": dict(covered="#eb5a46", other="#d9d9d9", study="#960000", edge_on="#eb5a46", edge_off="#c8c8c8",
                  outline="#5a5a5a", years=plt.get_cmap("viridis"), year_range=(0.0, 1.0)),
    "gray": dict(covered="#8c8c8c", other="white", study="black", edge_on="#8c8c8c", edge_off="#cfcfcf",
                 outline="#262626", years=plt.get_cmap("Greys"), year_range=(0.12, 0.95)),
}

plt.rcParams.update({"font.family": "Times New Roman", "font.size": FS, "pdf.fonttype": 42, "axes.linewidth": 0.6})

# Components shown in the inset (cryptocurrency itself is ~100% by construction and is left out)
INSET = ["GARCH", "value at risk", "expected shortfall", "VaR backtesting", "quantile regression", "deep learning", "volatility forecasting", "realized volatility",
         "intraday / high-frequency", "extreme value theory", "joint VaR-ES loss", "prediction intervals", "distribution shift / drift", "model confidence set",
         "conformal prediction", "adaptive conformal inference", "coverage guarantee", "delayed feedback"]
# Label placement (offset in points, horizontal and vertical alignment) where the default above-node label overlaps
_below = (0, -9, "center", "top")
OFFSETS = {"This study": (8, 0, "left", "center"), "model confidence set": (-7, 0, "right", "center"), 
           "volatility forecasting": (5, 5, "left", "bottom"), "realized volatility": (8, 0, "left", "center"), "GARCH": (9, 0, "left", "center"), "cryptocurrency": (-12, 0, "right", "center"),
           "coverage guarantee": _below, "prediction intervals": _below, "quantile regression": _below, "risk management application": (-4, -10, "left", "top"), "extreme value theory": _below}


def load():
    m = pd.read_csv(ROOT / "vosviewer/concept_layout_map.txt", sep="\t")
    net = pd.read_csv(ROOT / "vosviewer/concept_network.txt", sep="\t", header=None, names=["a", "b", "w"])
    crypto = pd.read_csv(ROOT / "results/concept_counts_crypto.csv").set_index("concept")
    works = pd.read_csv(ROOT / "data/processed/works.csv", usecols=["queries"])
    crypto.attrs["n"] = int(works["queries"].str.contains("crypto_risk_uq|crypto_var_es").sum())
    return m, net, crypto


def year_cmap(st):
    a, b = st["year_range"]
    return LinearSegmentedColormap.from_list("years", [st["years"](x) for x in np.linspace(a, b, 64)])


def draw_map(ax, m, net, colors, highlight, st):
    pos = m.set_index("id")[["x", "y"]]
    wmax = net["w"].max()
    for a, b, w in net.itertuples(index=False):
        on = a in highlight and b in highlight
        ax.plot(*zip(pos.loc[a], pos.loc[b]), color=st["edge_on"] if on else st["edge_off"],
                lw=0.25 + 1.6 * (w / wmax) ** 0.5, alpha=0.45 if on else 0.4, zorder=1, solid_capstyle="round")
    size = 18 + 260 * np.sqrt(m["weight<Papers>"] / m["weight<Papers>"].max())
    study = m["label"].str.startswith("This study").to_numpy()
    ax.scatter(m.loc[~study, "x"], m.loc[~study, "y"], s=size[~study], c=list(np.asarray(colors)[~study]),
               edgecolors=st["outline"], linewidths=0.5, zorder=3)
    ax.scatter(m.loc[study, "x"], m.loc[study, "y"], s=170, marker="*", c=st["study"], edgecolors=st["study"], zorder=4)
    for _, r in m.iterrows():
        bold = r["label"].startswith("This study")
        dx, dy, ha, va = OFFSETS.get(r["label"], (0, 5.5, "center", "bottom"))
        ax.annotate(r["label"], (r["x"], r["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS, fontweight="bold" if bold else "normal", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75))
    pad = 0.16 * (m["x"].max() - m["x"].min())
    ax.set_xlim(m["x"].min() - pad, m["x"].max() + pad)
    ax.set_ylim(m["y"].min() - pad, m["y"].max() + 0.6 * pad)
    ax.axis("off")  # aspect left free so the layout fills the panel (VOSviewer distances are relative)


def add_inset(fig, crypto, bar_colors, st):
    d = crypto.loc[INSET, "share_pct"].sort_values()
    ax = fig.add_axes([0.83, 0.08, 0.13, 0.50])
    ax.barh(range(len(d)), d.values, color=[bar_colors[c] for c in d.index], edgecolor=st["outline"],
            linewidth=0.4, height=0.7)
    ax.set_yticks(range(len(d)), [l.replace(" / ", "/") for l in d.index], fontsize=FS)
    for i, v in enumerate(d.values):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=FS)
    ax.set_xlim(0, d.max() * 1.35)
    ax.set_xlabel(f"% of {crypto.attrs['n']} crypto studies", fontsize=FS)
    ax.tick_params(axis="both", labelsize=FS, width=0.5, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.patch.set_alpha(0.0)


def figure(profile, style, kind, with_bar, m, net, crypto, out):
    p, st = PROFILES[profile], STYLES[style]
    fig = plt.figure(figsize=(p["width_mm"] / 25.4, p["height_mm"] / 25.4))
    ax = fig.add_axes([0.0, 0.0, 0.62 if with_bar else 1.0, 1.0])  # lower-right corner left free for the inset
    covered = m["score<Study coverage>"] > 0
    if kind == "study":
        colors = np.where(covered, st["covered"], st["other"])
        draw_map(ax, m, net, colors, set(m.loc[covered, "id"]), st)
        handles = [Line2D([], [], marker="*", ls="", ms=10, color=st["study"], label="This study (position annotation)"),
                   Line2D([], [], marker="o", ls="", ms=6, mfc=st["covered"], mec=st["outline"],
                          label="Component in this study"),
                   Line2D([], [], marker="o", ls="", ms=6, mfc=st["other"], mec=st["outline"], label="Other concept")]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=False, fontsize=FS,
                   handletextpad=0.3)
        bar_colors = {c: st["covered"] if c in set(m.loc[covered, "label"]) else st["other"] for c in INSET}
    else:
        yr = m["score<Avg. pub. year>"]
        lo, hi = yr.min(), yr.max()
        cmap = year_cmap(st)
        colors = np.array([to_hex(cmap((v - lo) / (hi - lo))) for v in yr])
        draw_map(ax, m, net, colors, set(), st)  # neutral links: color encodes year only
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
        cax = fig.add_axes([0.77, 0.93, 0.2, 0.02]) if with_bar else fig.add_axes([0.77, 0.09, 0.2, 0.02])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(range(int(np.ceil(lo)), int(hi) + 1))
        cb.set_label("Average publication year", fontsize=FS)
        cb.ax.tick_params(labelsize=FS, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
        bar_colors = dict(zip(m["label"], colors))  # bars share the color of their node
    if with_bar:
        add_inset(fig, crypto, bar_colors, st)
    name = f"Fig_concepts_{'study' if kind == 'study' else 'year'}_{'bar' if with_bar else 'plain'}"
    for ext in p["formats"]:
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(out / f"{name}.{ext}", dpi=p["dpi"], facecolor="white", **kw)
    plt.close(fig)
    return name


def main():
    m, net, crypto = load()
    for profile in sys.argv[1:] or list(PROFILES):
        for style in STYLES:
            out = ROOT / "results" / f"figures_{profile}" / style
            out.mkdir(parents=True, exist_ok=True)
            for kind in ("study", "year"):
                for with_bar in (False, True):
                    print(f"{profile}/{style}:", figure(profile, style, kind, with_bar, m, net, crypto, out))


if __name__ == "__main__":
    main()
