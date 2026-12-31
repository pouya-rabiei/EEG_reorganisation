"""Figure 4: within-network topology at 20% density."""
from common import *


def heatmaps(fig, area):
    data = effects_for(["within_topology"])
    data = data[data.level == "20"]
    for i, measure in enumerate(CON):
        group = area[i].subgridspec(1, 2, wspace=.09)
        for j, metric in enumerate(["Clustering", "Efficiency"]):
            ax = fig.add_subplot(group[j])
            ax.set(xlim=(0, 4), ylim=(6, 0))
            ax.set_title(metric, pad=28)
            ax.set_xticks(np.arange(4)+.5, BANDS)
            ax.xaxis.tick_top()
            ax.set_yticks(np.arange(6)+.5, TOPO if not j else [])
            ax.tick_params(length=0, pad=6)
            ax.set_frame_on(False)
            rows = data[(data.measure == measure) &
                        (data.metric == "within_network_" + metric.lower())]
            table = rows.set_index(["network", "band"], verify_integrity=True)
            for y, network in enumerate(TOPO):
                for x, band in enumerate(BANDS):
                    row = table.loc[(network, band)]
                    cell(ax, x, y, row)
                    if row.BF10 >= 3:
                        ax.texts[-1].set_fontweight("bold")


if __name__ == "__main__":
    fig = plt.figure(figsize=(8.3, 12))
    grid = fig.add_gridspec(2, 1, left=.16, right=.99, top=.88, bottom=.1, hspace=.36)
    heatmaps(fig, grid)
    for y, name in zip([.965, .515], ["A   AEC", "B   dWPLI"]):
        fig.text(.025, y, name, **TITLE)
    scale(fig, .054).set_label("Hedges’ g (T − NT)     ·     Cells: BF₁₀     ·     Outline: BF₁₀ ≥ 3", fontsize=SMALL)
    save(fig, "Fig4_topology_heatmaps")
