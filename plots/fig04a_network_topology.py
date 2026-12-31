from common import *


def heatmap(fig):
    data = effects_for(["within_topology"])
    for k in range(4):
        measure = list(CON)[k//2]
        metric = ["Clustering", "Efficiency"][k%2]
        ax = fig.add_axes([.12+k*.218, .30, .211, .46])
        ax.set(xlim=(0,4), ylim=(6,0), title=metric)
        ax.set_xticks(np.arange(4)+.5, list("θαβγ"))
        ax.set_yticks(np.arange(6)+.5, TOPO if not k else [""]*6)
        ax.tick_params(length=0)
        ax.set_frame_on(False)
        rows = data[(data.measure==measure) & data.metric.str.endswith(metric.lower())]
        for r in rows.itertuples():
            cell(ax, BANDS.index(r.band), TOPO.index(r.network), r)
    for x, label in zip([.32,.765], CON.values()):
        fig.text(x,.90,label,ha="center",**TITLE)
    scale(fig,.17).set_label("Hedges’ g (T − NT); cells: BF₁₀; outline: BF₁₀ ≥ 3")


if __name__ == "__main__":
    fig = plt.figure(figsize=(WIDTH,5.8))
    heatmap(fig)
    save(fig,"Fig4A")
