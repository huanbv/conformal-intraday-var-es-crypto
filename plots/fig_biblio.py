"""Copies the bibliometric figures into manuscript/figures: concept map with share panel, density view without empty margins, and a bar chart of concept combinations."""
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
BIB = HERE.parent / "bibliometric" / "results"
OUT = HERE / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def concepts():
    Image.open(BIB / "figures_ijf/color/Fig_concepts_study_bar.png").convert("RGB").resize((3000, 2368), Image.LANCZOS).save(OUT / "concepts.png", dpi=(450, 450))


def density():
    im = Image.open(BIB / "images/terms_all_density.png").convert("RGB")
    w, h = im.size
    a = np.asarray(im.convert("L"), float)
    # the background of the density view is uniform: keep the rows that show labels or density, with a margin
    rows = np.flatnonzero((a[:, int(.02 * w):int(.98 * w)].std(1)) > 3)
    top, bot = max(rows.min() - 30, 0), min(rows.max() + 30, h)
    im.crop((0, top, w, bot)).save(OUT / "density.png", dpi=(300, 300))
    print("density", im.size, "->", (w, bot - top))


def gap():
    g = pd.read_csv(BIB / "gap_combinations.csv")
    g["key"] = g.combination.str.split().str[0]
    g["label"] = g.combination.str.split(" ", n=1).str[1].str.replace("conformal", "conformal").map(lambda s: "\n".join(textwrap.wrap(s, 52)))
    g = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(150 / 25.4, 110 / 25.4))
    y = np.arange(len(g))
    ax.barh(y, g.papers, color="#2f6f9f", height=0.68)
    for yi, v in zip(y, g.papers):
        ax.text(v + g.papers.max() * .012, yi, str(v), va="center", fontweight="bold" if v == 0 else "normal")
    ax.set_yticks(y, g.label, linespacing=0.95); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Records"); ax.set_xlim(0, g.papers.max() * 1.08)
    fig.savefig(OUT / "gap.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "gap.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    concepts(); density(); gap(); print("ok")
