"""PRE NBS: uncorrected edge statistics below, suprathreshold edges above."""
from common import *
from matplotlib.lines import Line2D

THRESHOLD=3.0


def main():
    stats=pd.read_csv(PRE/"NBS.csv")
    fig,axes=plt.subplots(2,4,figsize=(13.5,10))
    fig.subplots_adjust(left=.106,right=.99,bottom=.265,top=.93,hspace=.34,wspace=.06)
    limit=4
    for row,(c,label) in enumerate(CON.items()):
        fig.text(.015,.966-row*.385,label,weight="bold",size=17)
        for col,band in enumerate(BANDS):
            ax=axes[row,col]
            edge=pd.read_csv(PRE/f"edges_{c}_{band}.csv")
            parcels=pd.unique(pd.concat([edge.parcel1,edge.parcel2]))
            parcels=sorted(parcels,key=lambda s:NET.index(s.split("_")[2]))
            assert len(parcels)==100 and len(edge)==4950
            pos={v:k for k,v in enumerate(parcels)}
            i,j=np.sort([edge.parcel1.map(pos),edge.parcel2.map(pos)],axis=0)
            t=np.full((100,100),np.nan)
            t[j,i]=edge.t
            assert np.isfinite(t).sum()==4950
            limit=max(limit,int(np.ceil(edge.t.abs().max())))
            mat=ax.imshow(t,cmap="turbo",interpolation="nearest",extent=(0,100,100,0))
            bounds=np.cumsum([0]+[sum(p.split("_")[2]==n for p in parcels) for n in NET])
            mid=(bounds[1:]+bounds[:-1])/2
            for k in bounds[1:-1]:
                ax.plot([0,k,k],[k,k,100],color="white",lw=.65)
                ax.plot([k,k,100],[0,k,k],color=".85",lw=.55)
            ax.plot([0,100],[0,100],color=".3",lw=.65)
            rows=stats[(stats.con==c)&(stats.band==band)&(stats.threshold==THRESHOLD)]
            best=rows.loc[rows.edges.idxmax()]
            ids=edge[str(THRESHOLD)].to_numpy()
            above=ids>0
            top=above & (ids==best.component)
            assert np.array_equal(above,edge.t.abs()>THRESHOLD)
            assert top.sum()==best.edges and above.sum()==rows.edges.sum()
            for mask,filled in [(above&~top,False),(top,True)]:
                colors=np.where(edge.t[mask]>0,"#b62a06","#3046a3")
                ax.scatter(j[mask]+.5,i[mask]+.5,s=17 if filled else 10,
                           facecolors=colors if filled else "white",edgecolors="black" if filled else colors,
                           lw=.75,zorder=5,clip_on=False)
            ax.set(xlim=(0,100),ylim=(100,0))
            ax.set_title(f"{band}  ·  {int(best.edges)} edges\n$p_{{FDR}}$ = {best.test_fdr:.3f}",fontsize=13)
            ax.set_xticks(mid,NET if row else [""]*7,rotation=60,ha="right",rotation_mode="anchor")
            ax.set_yticks(mid,NET if col==0 else [""]*7)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(True)
    for ax in axes.flat:
        ax.images[0].set_clim(-limit,limit)
    bar=fig.colorbar(mat,cax=fig.add_axes([.12,.075,.33,.018]),orientation="horizontal")
    bar.set_label("Edge t statistic (T − NT), uncorrected")
    fig.legend(handles=[Line2D([],[],ls="",marker="o",mec="black",mfc=face,
                label=f"|t| > {THRESHOLD}: {desc}") for face,desc in
                [(".45","largest component"),("white","other edges")]],
                loc="center left",bbox_to_anchor=(.54,.072),frameon=False)
    fig.text(.56,.022,"Red: T > NT     ·     Blue: T < NT")
    save(fig,"Fig6_NBS")


if __name__=="__main__":
    main()
