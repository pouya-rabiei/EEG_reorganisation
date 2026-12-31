from common import *

folder=ROOT/"05_Regression"
results=pd.read_csv(folder/"results.csv")
points=pd.read_csv(folder/"points.csv")
lines=pd.read_csv(folder/"lines.csv")

def draw(ax,r):
    d=points[points.feature==r.feature]
    curve=lines[lines.feature==r.feature]
    ax.scatter(d.z,d.adjusted,color="#355576",s=24,alpha=.79)
    ax.plot(curve.z,curve.fit,color="#70246b",lw=2)
    ax.fill_between(curve.z,curve.low,curve.high,color="#70246b",alpha=.14)
    ax.set_title(f"{r.feature}\nβ = {r.beta:.2f}    $p_{{FDR}}$ = {r.q:.3f}",fontsize=14)
    ax.set_xlabel("Baseline efficiency (SD)")
    ax.set_ylabel("Adjusted pain at 6 months")
    ax.grid(axis="y",alpha=.18)

fig,axes=plt.subplots(3,2,figsize=(12,13),layout="constrained")
for ax,r in zip(axes.flat,results.itertuples()):
    draw(ax,r)
axes[-1,-1].axis("off")
save(fig,"S7")
