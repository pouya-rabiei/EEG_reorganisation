from common import *

def connectivity():
    fig,axes=plt.subplots(2,4,figsize=(WIDTH,9.2))
    fig.subplots_adjust(left=.118,right=.99,bottom=.22,top=.94,wspace=.05,hspace=.23)
    fc=effects_for(["within_FC","between_FC"])
    for i,(c,label) in enumerate(CON.items()):
        fig.text(.025,.96-i*.40,["A   AEC (amplitude coupling)", "B   dWPLI (phase coupling)"][i],**TITLE)
        for j,b in enumerate(BANDS):
            ax=axes[i,j]
            ax.set(xlim=(0,7),ylim=(7,0),aspect="equal")
            ax.set_xticks(np.arange(7)+.5,NET if i else [""]*7,rotation=55,ha="right")
            ax.set_yticks(np.arange(7)+.5,NET if not j else [""]*7)
            ax.set_frame_on(False)
            ax.tick_params(length=0)
            ax.text(6.8,.7,b,ha="right",**TITLE)
            rows=fc[(fc.measure==c)&(fc.band==b)]
            assert len(rows)==28
            for r in rows.itertuples():
                ids=[NET.index(n) for n in r.network.split("__")]
                cell(ax,min(ids),max(ids),r,len(ids)==1)
    scale(fig,.09).set_label("Hedges’ g (T − NT)     ·     Cells: BF₁₀     ·     Diagonal: within-network")
    save(fig,"Fig5")



if __name__=="__main__":
    connectivity()
