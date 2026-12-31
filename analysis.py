"""Effect sizes, sensitivity analyses and adjusted comparisons."""
import hashlib, json, os
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import pingouin as pg
from threadpoolctl import threadpool_limits

threadpool_limits(1)
from config import S as source
cfg=json.loads((source/'config.json').read_text())
bands=['Theta','Alpha','Beta','Gamma']
P=pd.read_csv(source/'participants.csv').set_index('sid')
K=['measure','band','network','metric']

def seed(ids,key):
    return int(hashlib.sha256((str(cfg['seed'])+key+','.join(ids)).encode()).hexdigest()[:8],16)
def bf(t,n,m,r=.707):
    return pg.bayesfactor_ttest(float(t),int(n),int(m),r=r) if np.isfinite(t) else np.nan
def diff_g(a,b,n,m,va,vb):
    delta=a-b
    sd=np.sqrt(np.maximum(0,((n-1)*va+(m-1)*vb)/(n+m-2)))
    with np.errstate(invalid='ignore',divide='ignore'):
        t=np.where(sd>0,delta/sd/np.sqrt(1/n+1/m),np.nan)
    return delta,t*np.sqrt(1/n+1/m)*(1-3/(4*(n+m)-9)),t
def weights(ids,b):
    rng=np.random.default_rng(seed(ids,'bootstrap'))
    return rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=b).astype(float)
def moments(x,idx):
    n=len(x);mu=idx@x/n
    return mu,np.maximum(0,(idx@(x*x)-n*mu**2)/(n-1))
def summary(w,priors=True):
    ids=w.dropna().index
    a,b=[w.loc[ids[P.loc[ids,'T']==k]] for k in [1,0]]
    n,m=len(a),len(b)
    if min(n,m)<2:return pd.DataFrame(dict(n_T=n,n_NT=m),index=w.columns)
    x,y=a.values,b.values
    u,v=x.mean(0),y.mean(0)
    va,vb=x.var(0,ddof=1),y.var(0,ddof=1)
    delta,g,t=diff_g(u,v,n,m,va,vb)
    B=cfg['bootstrap']
    # Centre to reduce cancellation in resampled variances
    mu,sa=moments(x-u,weights(a.index,B))
    mv,sb=moments(y-v,weights(b.index,B))
    sa[sa<1e-14*va]=0;sb[sb<1e-14*vb]=0
    bd,bg,_=diff_g(mu+u,mv+v,n,m,sa,sb)
    dl,dh=np.percentile(bd,[2.5,97.5],axis=0)
    gl,gh=np.nanpercentile(bg,[2.5,97.5],axis=0)
    r=pd.DataFrame(dict(n_T=n,n_NT=m,mean_T=u,mean_NT=v,sd_T=np.sqrt(va),sd_NT=np.sqrt(vb),diff=delta,g=g,t=t,diff_low=dl,diff_high=dh,g_low=gl,g_high=gh,valid_g=np.isfinite(bg).sum(0),valid_diff=B,zero_variance=(va+vb)==0),index=w.columns)
    if priors:
        for col,scale in [('BF10',.707),('BF10_r_0_354',.354),('BF10_r_1_000',1)]:
            r[col]=[bf(q,n,m,scale) for q in t]
        r['BF01']=1/r.BF10
    return r
def summarize(w,priors=True):
    groups=defaultdict(list)
    for c in w:groups[tuple(w[c].dropna().index)].append(c)
    return pd.concat([summary(w[cols[j:j+96]],priors) for cols in groups.values() for j in range(0,len(cols),96)])
def wide(data):
    return data.pivot(index='sid',columns=K,values='value').loc[P.index]

if __name__=='__main__':
    import inference, adjust
    work=source
    work.mkdir(exist_ok=True)
    os.chdir(work)
    data=pd.read_csv(source/'outcomes.csv')
    results=[]
    for level,d in data.groupby('level'):
        domains=d.set_index(K).domain.groupby(level=K).first()
        results.append(summarize(wide(d)).join(domains).assign(level=level))
    effects=pd.concat(results).reset_index()
    effects.to_csv('effects.csv',index=False)
    inference.run()
    adjust.adjust()
    adjust.null_summary()
