"""PRE participant distributions for the supplement."""
from common import *
from matplotlib.lines import Line2D


def boxes(ax, data, labels, title, column="network"):
    rng = np.random.default_rng(42)
    for group, shift in [(1, -.19), (0, .19)]:
        _, color, marker = GROUPS[group]
        subset = data[data["T"] == group]
        for j, label in enumerate(labels):
            values = subset.loc[subset[column] == label, "value"].dropna()
            if values.empty:
                raise ValueError(f"Missing data: {title}, {group}, {label}")
            x = j + shift
            ax.boxplot(values, positions=[x], widths=.33, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor=color+"40", edgecolor=color),
                       medianprops=dict(color="black", linewidth=1.4))
            ax.scatter(x + rng.uniform(-.12, .12, len(values)), values,
                       color=color, marker=marker, s=10, linewidths=0)
    ax.margins(y=.21)
    for j,label in enumerate(labels):
        bf = data.loc[data[column]==label,"BF10"].iloc[0]
        ax.text(j,.95,f"{bf:.2f}",transform=ax.get_xaxis_transform(),va="top",ha="center",fontsize=11)
    ax.set_title(title, loc="left")
    ax.set_xticks(range(len(labels)), [n.replace("__", "–") for n in labels],
                  rotation=55 if len(labels)>10 else 0, ha="right" if len(labels)>10 else "center")
    ax.set_xlim(-.55, len(labels)-.45)
    ax.grid(axis="y", color=".92")
    ax.set_axisbelow(True)


def finish(fig, name):
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", label=l)
               for l,c,m in GROUPS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    save(fig, name)


def fooof(data):
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 10), sharex=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.06, top=.90, hspace=.39)
    for ax, metric, title in zip(axes, ["exponent_mean","offset_mean","alpha_pw_mean"],
            ["A   Aperiodic exponent","B   Aperiodic offset","C   Alpha-peak height"]):
        boxes(ax, data[data.metric == metric], NET, title)
    finish(fig, "S3")


def connectivity(data):
    pairs = [a+"__"+b for i,a in enumerate(NET) for b in NET[i+1:]]
    for letter, (key, name) in zip("AB", CON.items()):
        fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 12), sharex=True)
        fig.subplots_adjust(left=.08, right=.98, top=.93, bottom=.16, hspace=.38)
        for ax, band in zip(axes, BANDS):
            rows = data[(data.measure == key) & (data.band == band)]
            boxes(ax, rows, pairs, f"{name}   ·   {band}")
        finish(fig, "S6" + letter + "_between_" + name)


if __name__ == "__main__":
    subjects = pd.read_csv(S / "participants.csv")[["sid", "T"]]
    data = pd.read_csv(S / "outcomes.csv").merge(subjects, on="sid", validate="many_to_one")
    keys = ["measure","network","metric","band","level","domain"]
    data = data.merge(pd.read_csv(S/"effects.csv")[keys+["BF10"]],on=keys,validate="m:1")
    for domain,number in [("within_topology","S4"),("within_FC","S5")]:
        d = data[(data.domain==domain)&data.level.isin(["20","FC"])]
        for (measure,metric),group in d.groupby(["measure","metric"]):
            fig,axes=plt.subplots(4,1,figsize=(WIDTH,12),sharex=True)
            fig.subplots_adjust(top=.92,bottom=.06,hspace=.44)
            for ax,band in zip(axes,BANDS):
                boxes(ax,group[group.band==band],TOPO if number=="S4" else NET,
                      f"{CON[measure]}   {metric.split('_')[-1].capitalize()}   ·   {band}")
            finish(fig,f"{number}_{measure}_{metric}")
    fooof(data[data.domain == "FOOOF"])
    connectivity(data[data.domain == "between_FC"])
