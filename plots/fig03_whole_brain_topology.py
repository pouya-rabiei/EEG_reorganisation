from common import *
people=pd.read_csv(S/'participants.csv')
rng=np.random.default_rng(42)


df=pd.read_csv(S/"outcomes.csv")
df=df[(df.level=="20")&(df.domain=="whole")].merge(people[["sid","T"]],on="sid",validate="m:1")
fig,axes=plt.subplots(2,2,figsize=(WIDTH,9))
fig.subplots_adjust(hspace=.59,wspace=.26,left=.085,right=.99,top=.86)
for i,ax in enumerate(axes.flat):
    c=list(CON)[i//2]
    metric=["global_clustering","global_efficiency"][i%2]
    for t,(label,color,m) in GROUPS.items():
        part=df[(df["T"]==t)&(df.metric==metric)&(df.measure==c)]
        x=np.arange(4)+(-.17 if t else .17)
        vals=[part.loc[part.band==b,"value"] for b in BANDS]
        for body in ax.violinplot(vals,x,widths=.33,showextrema=False)["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(.55)
        ax.boxplot(vals,positions=x,widths=.085,showfliers=False,medianprops=dict(color="black"))
        for xx,y in zip(x,vals):
            ax.scatter(xx+rng.uniform(-.06,.06,len(y)),y,color=color,s=5,marker=m)
        ax.plot(x,[v.mean() for v in vals],color=color,marker=m,label=label,ms=4)
    ax.set_title("ABCD"[i]+"    "+CON[c],loc="left")
    bf=effects_for(["whole"])
    bf=bf[(bf.measure==c)&(bf.metric==metric)].set_index("band")
    ax.set_xticks(range(4),[f"{b}\n{bf.loc[b,'BF10']:.2f}" for b in BANDS])
    ax.set_ylabel(["Clustering coefficient","Global efficiency"][i%2])
    ax.grid(axis="y",alpha=.2)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
save(fig,"Fig3")
