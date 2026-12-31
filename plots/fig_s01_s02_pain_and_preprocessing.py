from common import *

people=pd.read_csv(S/"participants.csv")
rng=np.random.default_rng(42)
demo=pd.read_csv(PRE/"PRE_efficiency_pain.csv").rename(columns={"sid":"subject","pain_baseline":"pain"})
data=people.merge(demo,left_on="sid",right_on="subject",validate="1:1")
assert len(data)==len(people)
fig,axes=plt.subplots(1,2,figsize=(WIDTH,5.7),sharey=True,layout="constrained")
for ax,(t,(label,color,m)) in zip(axes,GROUPS.items()):
    values=data.loc[data["T"]==t,["pain","pain_6m"]].dropna().values
    xx=[0,1]+rng.uniform(.13,.34,values.shape)
    ax.plot(xx.T,values.T,color=".75",alpha=.32,lw=.55)
    for j,y in enumerate(values.T):
        body=ax.violinplot(y,[j-.06],widths=.74,showextrema=False)["bodies"][0]
        v=body.get_paths()[0].vertices
        v[:,0]=np.minimum(v[:,0],j-.06)
        body.set_facecolor(color)
        body.set_alpha(.82)
        ax.boxplot(y,positions=[j],widths=.1,showfliers=False,patch_artist=True,
                   boxprops=dict(facecolor=color,alpha=.8),medianprops=dict(color="black"))
        ax.scatter(xx[:,j],y,s=10,color=color,edgecolor="white",lw=.2)
    ax.set_xticks([0,1],["Baseline","Six months"])
    ax.set(xlim=(-.5,1.48),ylim=(-.3,10.3))
    ax.set_title(label,color=color,loc="left")
    ax.grid(axis="y",alpha=.18)
axes[0].set_ylabel("Pain intensity (0–10)")
save(fig,"S1")

from common import *
from matplotlib.colors import LogNorm

people=pd.read_csv(S/"participants.csv")
qc=pd.read_csv(PRE/"qc.csv")
d=people.merge(qc,left_on="sid",right_on="subject",validate="1:1",suffixes=("_saved",""))
assert len(d)==len(people) and d.n_epochs_after_autoreject.eq(d.n_epochs_after_autoreject_saved).all()
rng=np.random.default_rng(42)
fig,axs=plt.subplots(2,2,figsize=(WIDTH,9),layout="constrained")
for ax,field,title in zip(axs.flat,["n_bad_chans","n_removed_icas_total","n_epochs_dropped","n_epochs_after_autoreject"],
                          ["A    Bad channels","B    ICA components removed","C    Epochs dropped","D    Epochs retained"]):
    for j,(t,(label,color,m)) in enumerate(GROUPS.items()):
        y=d.loc[d["T"]==t,field]
        ax.boxplot(y,positions=[j],widths=.55,patch_artist=True,boxprops=dict(facecolor=color,alpha=.58),medianprops=dict(color="black"),showfliers=False)
        ax.scatter(j+rng.uniform(-.19,.19,len(y)),y,color=color,s=10,lw=.3,edgecolors="white",zorder=3)
    ax.set_xticks([0,1],["Transitioners","Non-transitioners"])
    stats=pd.read_csv(PRE/"comparisons.csv")
    bf=stats.loc[stats.feature==field,"BF10"].iloc[0]
    ax.set_title(f"{title}   (BF₁₀ = {bf:.2f})",loc="left",fontsize=14)
    ax.grid(axis="y",alpha=.2)
    ax.set_ylabel("Count")
save(fig,"S2")
