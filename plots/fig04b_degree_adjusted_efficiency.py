from common import *

d=pd.read_csv(S/"highlighted.csv")
d["order"]=d.network.map(TOPO.index)
d=d.sort_values(["order","band","measure"],ascending=[True,True,False]).reset_index(drop=True)
fig=plt.figure(figsize=(12,6.8))
ax=fig.add_axes([.60,.15,.38,.70])
ax.axvline(0,color=".65")
for i,r in d.iterrows():
    for prefix,dy,c,marker,label in [("",-.14,"#203b61","o","Observed"),("delta_",.14,".4","D","Minus degree-preserving null")]:
        g,lo,hi=[r[prefix+k] for k in ["g","g_low","g_high"]]
        ax.errorbar(g,i+dy,xerr=[[g-lo],[hi-g]],fmt=marker,mfc="white" if prefix else c,color=c,lw=2,
                    label=label if not i else None)
    if i and r.network!=d.iloc[i-1].network:
        ax.axhline(i-.5,color=".88")
for net,part in d.groupby("network"):
    y=.85-.14*(part.index.to_numpy().mean()+.5)
    fig.text(.015,y,net,va="center",weight="bold")
    brain=fig.add_axes([.109,y-.07,.282,.14])
    brain.imshow(plt.imread(PRE/(net+".png")))
    brain.axis("off")
ax.set_yticks(range(len(d)),[f"{r.band} {CON[r.measure]}\nBF₁₀ = {r.BF10:.2f}" for r in d.itertuples()])
ax.set_ylim(len(d)-.5,-.5)
ax.grid(axis="x",color=".92")
ax.set_xlabel("Hedges’ g (T − NT), 95% CI")
fig.legend(loc="upper center",ncol=2,frameon=False)
save(fig,"Fig4B")
