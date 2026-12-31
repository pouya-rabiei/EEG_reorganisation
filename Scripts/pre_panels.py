"""Run with the T_NT directory as argument, or place this script in its code folder."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
PRE = ROOT / "PRE"
S = ROOT / "pre_eeg_sensitivity"
OUT = PRE / "FIGURES" / "paper_panels"
NET = ["Vis","SomMot","DorsAttn","SalVentAttn","Limbic","Cont","Default"]
TOPO = [n for n in NET if n != "Limbic"]
BANDS = ["Theta","Alpha","Beta","Gamma"]
CON = {"aec":"AEC","dwpli":"dWPLI"}
GROUPS = {1:("Transitioners","#D55E00","o"), 0:("Non-transitioners","#009E73","s")}
plt.rcParams.update({"font.family":"Arial","font.size":9,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False})
effects = pd.read_csv(S/"effects.csv")
effects = effects[effects.level.isin(["20","FC","spectral"])]
topo = effects[effects.domain=="within_topology"]
hits = topo[(topo.metric=="within_network_efficiency") & (topo.BF10>=3)].copy()
hits["order"] = hits.network.map(TOPO.index)
hits = hits.sort_values(["order","BF10"],ascending=[True,False])


def save(fig,name):
    path = OUT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ["png","pdf"]:
        fig.savefig(path.with_suffix("."+ext),dpi=450,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)


def scale(fig,y=.08):
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-.8,.8),"turbo"),
                       cax=fig.add_axes([.33,y,.4,.022]),orientation="horizontal",
                       ticks=np.linspace(-.8,.8,5))
    bar.outline.set_visible(False)
    return bar


def cell(ax,x,y,r,diagonal=False):
    color = plt.cm.turbo((r.g+.8)/1.6)
    strong = r.BF10>=3
    ax.add_patch(Rectangle((x,y),1,1,fc=color,ec="white"))
    if strong or diagonal:
        ax.add_patch(Rectangle((x+.02,y+.02),.96,.96,fill=False,ec="#202020",lw=2 if strong else 1))
    ax.text(x+.5,y+.5,f"{r.BF10:.2f}",ha="center",va="center",
            color="white" if abs(r.g)>.52 else "black",weight="bold" if strong else "normal",
            fontsize=8 if diagonal or ax.get_xlim()[1]==7 else 10)


def heatmaps():
    fig,axes=plt.subplots(1,4,figsize=(11,4))
    fig.subplots_adjust(left=.1,right=.99,bottom=.27,top=.81,wspace=.04)
    for k,ax in enumerate(axes):
        c=list(CON)[k//2]
        metric=["Clustering","Efficiency"][k%2]
        ax.set(xlim=(0,4),ylim=(6,0),title=metric)
        ax.set_xticks(np.arange(4)+.5,list("θαβγ"),fontsize=11)
        ax.set_yticks(np.arange(6)+.5,TOPO if k==0 else [""]*6)
        ax.tick_params(length=0)
        ax.set_frame_on(False)
        rows=topo[(topo.measure==c)&topo.metric.str.endswith(metric.lower())]
        for r in rows.itertuples():
            cell(ax,BANDS.index(r.band),TOPO.index(r.network),r)
    for x,label in zip([.32,.77],CON.values()):
        fig.text(x,.93,label,ha="center",weight="bold",size=12)
    scale(fig,.13).set_label("Hedges’ g (T − NT)     ·     Cells: BF$_{10}$     ·     Outline: BF$_{10}$ ≥ 3")
    save(fig,"topology/heatmap")

    fig,axes=plt.subplots(2,4,figsize=(12,8))
    fig.subplots_adjust(left=.10,right=.99,bottom=.22,top=.94,wspace=.05,hspace=.23)
    fc=effects[effects.domain.isin(["within_FC","between_FC"])]
    for i,(c,label) in enumerate(CON.items()):
        fig.text(.025,.96-i*.40,label,weight="bold",size=13)
        for j,b in enumerate(BANDS):
            ax=axes[i,j]
            ax.set(xlim=(0,7),ylim=(7,0),aspect="equal")
            ax.set_xticks(np.arange(7)+.5,NET if i else [""]*7,rotation=45,ha="right")
            ax.set_yticks(np.arange(7)+.5,NET if not j else [""]*7)
            ax.set_frame_on(False)
            ax.tick_params(length=0)
            ax.text(6.8,.7,b,ha="right",size=12)
            rows=fc[(fc.measure==c)&(fc.band==b)]
            assert len(rows)==28
            for r in rows.itertuples():
                ids=[NET.index(n) for n in r.network.split("__")]
                cell(ax,min(ids),max(ids),r,len(ids)==1)
    scale(fig).set_label("Hedges’ g (T − NT)     ·     Cells: BF$_{10}$     ·     Diagonal: within-network")
    save(fig,"connectivity/within_between")


def forest():
    null=pd.read_csv(S/"null_comparisons.csv")
    rows=hits.merge(null[null.null_stat=="delta"],on=["measure","band","network","metric"],
                    suffixes=("","_null"),validate="one_to_one",how="left")
    fig,ax=plt.subplots(figsize=(7.8,3.6))
    ax.axvline(0,color=".6",lw=1)
    for i,r in rows.iterrows():
        for suffix,dy,marker,col,label in [("",-.15,"o","#203b61","Observed, 20% density"),
                    ("_null",.15,"D","#707070","Minus degree-preserving null")]:
            x,lo,hi=[r[k+suffix] for k in ["g","g_low","g_high"]]
            ax.errorbar(x,i+dy,xerr=[[x-lo],[hi-x]],fmt=marker,color=col,lw=2,
                        mfc="white" if suffix else col,label=label if i==0 else None)
        if i and r.network!=rows.iloc[i-1].network:
            ax.axhline(i-.5,color=".88")
    ax.set_yticks(range(len(rows)),[f"{r.network}    {r.band} {CON[r.measure]}" for r in rows.itertuples()])
    ax.invert_yaxis()
    ax.grid(axis="x",color=".92")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    ax.set_xlabel("Hedges’ g (T − NT) with 95% bootstrap intervals")
    save(fig,"topology/efficiency_forest")


def distributions():
    people=pd.read_csv(S/"participants.csv")[["sid","T"]]
    d=pd.read_csv(S/"outcomes.csv")
    d=d[d.level.isin(["20","spectral","FC"])].merge(people,on="sid",validate="many_to_one")
    rng=np.random.default_rng(42)
    for (domain,c,b,metric),part in d.groupby(["domain","measure","band","metric"],dropna=False):
        if domain=="global_FC" or domain=="whole":
            continue
        order={"FOOOF":NET,"within_topology":TOPO,"within_FC":NET,
               "between_FC":[a+"__"+z for i,a in enumerate(NET) for z in NET[i+1:]]}[domain]
        title={"alpha_pw_mean":"Alpha peak height","offset_mean":"Aperiodic offset",
               "exponent_mean":"Aperiodic exponent"}.get(metric)
        if not title:
            title=f"{CON[c]} · {b} · "+metric.replace("_"," ").capitalize()
        name=metric if domain=="FOOOF" else f"{metric}_{c}_{b}"
        draw(part,"network",order,title,f"{domain}/{name}",rng)
    for (c,metric),part in d[d.domain=="whole"].groupby(["measure","metric"]):
        draw(part,"band",BANDS,CON[c]+" · "+metric.replace("_"," ").capitalize(),
             f"whole/{metric}_{c}",rng,True)

    demo=pd.read_csv(S/json.loads((S/"config.json").read_text())["demographics"],
                     usecols=["subject","pain","pain_6m"]).rename(columns={"subject":"sid","pain":"pain_baseline"})
    scores=people.merge(demo,on="sid",how="left",validate="one_to_one")
    eff=d[d.metric.str.endswith("efficiency")].pivot(index="sid",columns=["measure","band","network"],values="value")
    eff.columns=["PRE_efficiency_"+"_".join(key) for key in eff.columns]
    assert eff.shape==(72,56) and eff.notna().all().all()
    scores["group"]=scores["T"].map({1:"T",0:"NT"})
    scores.drop(columns="T").join(eff,on="sid").to_csv(PRE/"PRE_efficiency_pain.csv",index=False,na_rep="NA")
    fig,axes=plt.subplots(1,2,figsize=(5.1,2.85),sharey=True,layout="constrained")
    for ax,(t,(label,color,m)) in zip(axes,GROUPS.items()):
        vals=scores.loc[scores["T"]==t,["pain_baseline","pain_6m"]].dropna().values
        print(label,len(vals))
        jitter=rng.uniform(-.07,.07,(len(vals),1))
        ax.plot((jitter+[.12,.88]).T,vals.T,color=color,alpha=.23,lw=.7)
        for k,x in enumerate([0,1]):
            cloud=ax.violinplot(vals[:,k],[x],widths=.55,showextrema=False)["bodies"][0]
            v=cloud.get_paths()[0].vertices
            v[:,0]=np.maximum(v[:,0],x) if k else np.minimum(v[:,0],x)
            cloud.set_facecolor(color)
            ax.scatter(jitter[:,0]+[.12,.88][k],vals[:,k],s=8,c=color,marker=m)
        ax.set(title=label,ylim=(-.4,10.3),xticks=[0,1],xticklabels=["Baseline","6 months"])
    axes[0].set_ylabel("Pain intensity (0–10)")
    save(fig,"pain/trajectory")


def draw(data,key,order,title,name,rng,violin=False):
    wide=len(order)>10
    fig,ax=plt.subplots(figsize=(15 if wide else 7.5,4 if wide else 3.4))
    handles=[]
    for t,(label,col,m) in GROUPS.items():
        handles.append(Line2D([],[],marker=m,color=col,ls="",label=label))
        for i,v in enumerate(order):
            y=data.loc[(data["T"]==t)&(data[key]==v),"value"].dropna().values
            x=i+(.2 if not t else -.2)
            if violin:
                body=ax.violinplot(y,[x],widths=.39,showextrema=False)["bodies"][0]
                body.set_facecolor(col)
                ax.hlines(np.median(y),x-.14,x+.14,color="black",zorder=4)
            else:
                ax.boxplot(y,positions=[x],widths=.34,showfliers=False,patch_artist=True,
                           boxprops=dict(facecolor=col,alpha=.3),medianprops=dict(color="black"))
            ax.scatter(x+rng.uniform(-.105,.105,len(y)),y,s=7,c=col,marker=m,lw=.15,edgecolor="white",zorder=3)
    ax.set_xticks(range(len(order)),[s.replace("__"," – ") for s in order],
                  rotation=48 if wide else 0,ha="right" if wide else "center")
    ax.set_title(title,loc="left",pad=12)
    ax.legend(handles=handles,ncol=2,loc="lower right",bbox_to_anchor=(1,1),frameon=False,fontsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=".93")
    save(fig,name)


if __name__=="__main__":
    heatmaps()
    forest()
    distributions()
