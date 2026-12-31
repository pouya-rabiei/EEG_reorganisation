"""Shared data paths and plotting settings."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import os
ROOT = Path(os.getenv("EEG_OUTPUT", Path(__file__).resolve().parents[2]/"reproduction")).resolve()
PRE = ROOT / "03_Group_level"
S = ROOT / "04_Sensitivity_analyses"
OUT = Path(os.getenv("EEG_FIGURE_DIR", ROOT / "06_Figures"))
WIDTH = 12
TITLE = {"fontsize": 16, "fontweight": "bold"}
LABEL = 14
SMALL = 12
plt.rcdefaults()
plt.rcParams.update({
    "axes.titlesize": TITLE["fontsize"], "axes.titleweight": TITLE["fontweight"],
    "font.size": LABEL, "axes.labelsize": LABEL, "figure.labelsize": LABEL,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})

NET = ["Vis","SomMot","DorsAttn","SalVentAttn","Limbic","Cont","Default"]
TOPO = [n for n in NET if n != "Limbic"]
BANDS = ["Theta","Alpha","Beta","Gamma"]
CON = {"aec":"AEC","dwpli":"dWPLI"}
GROUPS = {1:("Transitioners","#D55E00","o"), 0:("Non-transitioners","#009E73","s")}

def save(fig, name):
    path = OUT / ("Supplementary" if name.startswith("S") else "Main") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for layer in ax.collections:
            layer.set_rasterized(False)
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=400)
    plt.close(fig)


def effects_for(domain):
    data = pd.read_csv(S / "effects.csv")
    return data[data.level.isin(["20", "FC", "spectral"]) & data.domain.isin(domain)]


def selected():
    data = effects_for(["within_topology"])
    rows = data[(data.metric == "within_network_efficiency") & (data.BF10 >= 3)].copy()
    rows["order"] = rows.network.map(TOPO.index)
    return rows.sort_values(["order", "band", "measure"], ascending=[True, True, False])


def scale(fig, y=.15):
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-.8, .8), "turbo"),
                       cax=fig.add_axes([.33, y, .4, .022]), orientation="horizontal",
                       ticks=np.linspace(-.8, .8, 5))
    bar.outline.set_visible(False)
    return bar


def cell(ax, x, y, r, diagonal=False):
    color = plt.cm.turbo((r.g + .8) / 1.6)
    ax.add_patch(Rectangle((x, y), 1, 1, fc=color, ec="white"))
    if diagonal or r.BF10 >= 3:
        ax.add_patch(Rectangle((x+.02, y+.02), .96, .96, fill=False, ec="black", lw=1.5))
    ax.text(x+.5, y+.5, f"{r.BF10:.2f}", ha="center", va="center",
            color="white" if abs(r.g) > .52 else "black", fontsize=11)
