"""Supplementary sensitivity figures S8–S11."""
from common import *

d=selected().reset_index(drop=True)
keys=['measure','band','network','metric']
h=d[keys].merge(pd.read_csv(S/'highlighted.csv'),on=keys,validate='1:1')
names=[f'{r.network} {r.band.lower()} {CON[r.measure]}' for r in d.itertuples()]
colors=['#244c84','#bb5315','#007957','#932d6b','#6a56b1']
def panels():
    fig,axes=plt.subplots(2,1,figsize=(11,9.5),layout='constrained')
    for ax in axes:
        ax.grid(axis='y',alpha=.18)
    return fig,axes

fig,(a,b)=panels()
for i,r in h.iterrows():
    x=[10,15,20,25,30]
    a.plot(x,[r[f'g_{j}'] for j in x],marker='os^Dv'[i],color=colors[i],lw=2,label=names[i])
    b.plot(x,[r[f'BF10_{j}'] for j in x],marker='os^Dv'[i],color=colors[i],lw=2)
for ax,y in [(a,0),(b,3)]:
    ax.set_xticks(x)
    ax.axhline(y,ls='--',lw=1,color='.3')
    ax.axvline(20,ls=':',color='.5')
a.set_title('A   Efficiency differences across graph densities',loc='left')
a.set_ylabel('Hedges’ g (T − NT)')
a.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=3,fontsize=12)
b.set_title('B   Evidence for a group difference',loc='left')
b.set(xlabel='Graph density (%)',ylabel='BF₁₀')
save(fig,'S8')

fig,(a,b)=panels()
for i,r in d.iterrows():
    a.plot([.354,.707,1],[r.BF10_r_0_354,r.BF10,r.BF10_r_1_000],marker='os^Dv'[i],color=colors[i],lw=2,label=names[i])
    z=h.iloc[i]
    b.plot([z.min_BF,z.max_BF],[i,i],color=colors[i],lw=3)
    b.plot(r.BF10,i,'os^Dv'[i],ms=9,color=colors[i])
a.set_xticks([.354,.707,1],['0.354','0.707','1.000'])
a.set(xlabel='Cauchy scale',ylabel='BF₁₀',ylim=(1.9,10.5))
a.axhline(3,color='.3',ls='--')
a.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,fontsize=12)
a.set_title('A   Prior scale',loc='left')
b.set_title('B   Leave-one-out estimates',loc='left')
b.set_yticks(range(5),names)
b.set(xscale='log',xlabel='BF₁₀ (log scale)',ylim=(4.6,-.6))
b.set_xticks([2,3,5,10,20,30],['2','3','5','10','20','30'])
b.minorticks_off()
b.axvline(3,color='.3',ls='--')
save(fig,'S9')

amp=pd.read_csv(S/'amplifier_sensitivity/efficiency_comparisons.csv')
h=h.merge(amp[keys+['adjusted_diff','adjusted_lo','adjusted_hi','adjusted_q']],on=keys,validate='1:1')
fig,ax=plt.subplots(figsize=(11,7.7),layout='constrained')
for j,(field,label) in enumerate([('demographic','Age and sex'),('global','Global connectivity'),('local','Within-network connectivity'),('adjusted','Amplifier')]):
    for i,r in h.iterrows():
        y=i+(j-1.5)*.16
        key=field+'_adjusted' if j!=3 else field
        ax.plot([r[key+'_lo'],r[key+'_hi']],[y,y],lw=1.8,color=colors[j])
        ax.plot(r[key if j!=3 else 'adjusted_diff'],y,'os^D'[j],color=colors[j],label=label if i==0 else None)
ax.axvline(0,color='.35',ls='--')
ax.set_yticks(range(5),[f'{name}\nAmplifier $p_{{FDR}}$ = {q:.3f}' for name,q in zip(names,h.adjusted_q)])
ax.invert_yaxis()
ax.set_xlabel('Adjusted efficiency difference (T − NT), 95% CI')
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
save(fig,'S10')

path=PRE/'NBS_thresholds.csv'
nbs=pd.read_csv(path if path.exists() else PRE/'NBS_threshold_2p5/comparison.csv')
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for j,(c,title) in enumerate(CON.items()):
    a,b=axes[:,j]
    for k,band in enumerate(BANDS):
        r=nbs[(nbs.measure==c)&(nbs.band==band)].sort_values('threshold')
        a.plot(r.threshold,r.largest_edges,'-'+'os^D'[k],color=colors[k],label=band,lw=2)
    a.set_title(title)
    a.legend(frameon=False,ncol=2)
    a.set_ylim(-2,70)
    q=nbs[nbs.measure==c].pivot(index='band',columns='threshold',values='p_FDR').loc[BANDS]
    assert q.nunique().eq(1).all()
    b.plot(q.columns,q.iloc[0],'-o',lw=2,color=colors[0])
    for x,v in q.iloc[0].items():
        b.text(x,v+.045,f'{v:.3f}',ha='center')
    b.axhline(.05,ls='--',color='.4')
    b.set(ylim=(0,1.2),xlabel='Component-forming |t| threshold')
    for ax in (a,b):
        ax.set_xticks(q.columns)
        ax.set_xlim(2.32,4.18)
        ax.grid(axis='y',alpha=.18)
axes[0,0].set_ylabel('Largest component (edges)')
axes[1,0].set_ylabel('Matrix $p_{FDR}$')
save(fig,'S11')
