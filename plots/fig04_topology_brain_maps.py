"""Figure 4: efficiency contrasts with BF10 ≥ 3. Run step 09 first."""
from common import *


def brain_maps(fig, area):
    data = selected()
    for i, measure in enumerate(CON):
        rows = data[data.measure == measure]
        group = area[i].subgridspec(len(rows), 1, hspace=.30)
        for j, row in enumerate(rows.itertuples()):
            ax = fig.add_subplot(group[j])
            name = f"{measure}_{row.network}_{row.band}.png"
            ax.imshow(plt.imread(OUT / "Main" / "Fig4_surfaces" / name))
            ax.set_axis_off()
            ax.set_title(f"{row.network} · {row.band}", loc="left", fontsize=LABEL)
            color = plt.cm.turbo((row.g+.8)/1.6)
            ax.set_title(f"g = {row.g:+.3f}".replace("-", "−"), loc="right",
                         fontsize=LABEL, color=color)


if __name__ == "__main__":
    fig = plt.figure(figsize=(5, 10))
    grid = fig.add_gridspec(2, 1, left=.04, right=.96, top=.905, bottom=.06, hspace=.36)
    brain_maps(fig, grid)
    for y, name in zip([.96, .475], ["A   AEC", "B   dWPLI"]):
        fig.text(.04, y, name, **TITLE)
    fig.text(.50, .022, "Hedges’ g (T − NT)   ·   BF₁₀ ≥ 3", ha="center", fontsize=SMALL)
    save(fig, "Fig4_topology_brain_maps")
