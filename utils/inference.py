"""Permutation, global connectivity and leave-one-out analyses."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .effect_sizes import K, P, bands, bf, cfg, diff_g, seed, source, wide
from scipy.linalg import helmert
def schedule(ids,n):
    z=np.arange(len(ids))<n
    rng=np.random.default_rng(seed(ids,'perm'))
    return np.vstack([z,rng.permuted(np.broadcast_to(z,(cfg['permutations'],len(z))),axis=1)]).astype(float)
def welch(x,w,n):
    m=len(x)-n
    x=x-x.mean(0)
    u=w@x/n;v=(x.sum(0)-u*n)/m
    ss=w@(x*x)
    se=np.sqrt(np.maximum(0,(ss-n*u*u)/(n*(n-1))+(np.sum(x*x,0)-ss-m*v*v)/(m*(m-1))))
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.where((se==0)&(u==v),0,(u-v)/se)
def prob(null,obs):
    return (1+(null>=obs-1e-12).sum(axis=0))/(1+len(null))
def maxt(data):
    results=[];maxima={}
    for fam,total in cfg['families'].items():
        y=wide(data if fam=='all' else data[data.domain==fam])
        assert y.shape[1]==total and y.nunique().min()>1
        y=y.dropna()
        ids=P.loc[y.index].sort_values('T',ascending=False,kind='stable').index
        n=int(P.loc[ids,'T'].sum());m=len(ids)-n
        x=y.loc[ids].values
        w=schedule(ids,n)
        t=welch(x,w,n)
        np.testing.assert_allclose(t[0],stats.ttest_ind(x[:n],x[n:],equal_var=False).statistic,atol=1e-10)
        assert not np.isnan(t).any()
        obs=np.abs(t[0]);a=abs(t[1:]);mx=a.max(1);maxima[fam]=mx
        raw=prob(a,obs);adjusted=prob(mx[:,None],obs)
        assert np.all(adjusted>=raw)
        # Heteroscedastic check: independent participant signs on centred group residuals
        signs=np.random.default_rng(seed(ids,'wild')).choice([-1.,1.],size=w[1:].shape)
        u=x[:n]-x[:n].mean(0);v=x[n:]-x[n:].mean(0)
        mu=signs[:,:n]@u/n;mv=signs[:,n:]@v/m
        se2=((u*u).mean(0)-mu**2)/(n-1)+((v*v).mean(0)-mv**2)/(m-1)
        wt=np.abs(mu-mv)/np.sqrt(se2)
        assert np.isfinite(wt).all()
        wild=wt.max(1)
        ratio=x[:n].var(0,ddof=1)/x[n:].var(0,ddof=1)
        r=pd.DataFrame(dict(family=fam,size=total,n_T=n,n_NT=m,seed=seed(ids,'perm'),wild_seed=seed(ids,'wild'),permutations=len(mx),excluded=','.join(P.index.difference(ids)),variance_ratio_T_NT=ratio,t=t[0],p=raw,p_maxT=adjusted,global_p=prob(mx,obs.max()),wild_maxT=prob(wild[:,None],obs)),index=y.columns)
        results.append(r)
    pd.concat(results).to_csv('maxT.csv')
    pd.DataFrame(maxima).to_csv('permutation_maxima.csv',index=False)
def global_tests(w):
    rows=[];z=[]
    a=P['T'].eq(1).values
    def test(name,x):
        t=stats.ttest_ind(x[a],x[~a],equal_var=False)
        rows.append(dict(test=name,estimate=x[a].mean()-x[~a].mean(),statistic=t.statistic,df=t.df,p=t.pvalue))
    for c in ['aec','dwpli']:
        x=w[c].values
        assert x.shape==(72,4) and np.isfinite(x).all()
        z.append(stats.zscore(x,axis=0,ddof=1).mean(1))
        test(c+'_marginal',x.mean(1))
        v=x@helmert(4).T
        n,m=a.sum(),(~a).sum()
        delta=v[a].mean(0)-v[~a].mean(0)
        cov=(np.cov(v[a].T)*(n-1)+np.cov(v[~a].T)*(m-1))/(n+m-2)
        F=(delta@np.linalg.solve(cov,delta))*n*m/(n+m)*(n+m-4)/(3*(n+m-2))
        rows.append(dict(test=c+'_band',estimate=np.linalg.norm(delta),statistic=F,df1=3,df=n+m-4,p=stats.f.sf(F,3,n+m-4),**dict(zip(bands,x[a].mean(0)-x[~a].mean(0)))))
    test('group_measure',z[0]-z[1])
    r=pd.DataFrame(rows)
    r['q']=multipletests(r.p,method='fdr_bh')[1]
    r.to_csv('global_tests.csv',index=False)
def category(b):
    return np.searchsorted([1/30,1/10,1/3,1,3,10,30],b,side='right')
def loo(s):
    s=s.dropna()
    x=s.values;mask=P.loc[s.index,'T'].values.astype(bool)
    def stats_del(a):
        sel=np.r_[False,a].astype(int)
        n=a.sum()-sel
        y=x-x.mean()
        u=(y[a].sum()-np.r_[0,y]*sel)/n
        v=((y[a]**2).sum()-np.r_[0,y**2]*sel-n*u*u)/(n-1)
        return n,u,v
    n,u,va=stats_del(mask);m,v,vb=stats_del(~mask)
    d,g,t=diff_g(u,v,n,m,va,vb)
    b=np.array([bf(*q) for q in zip(t,n,m)])
    assert np.isfinite(b).all()
    change=abs(g[1:]-g[0])
    return dict(n_valid=len(x),diff=d[0],g=g[0],BF10=b[0],min_diff=d[1:].min(),max_diff=d[1:].max(),min_g=g[1:].min(),max_g=g[1:].max(),largest_change=change.max(),largest_sid=s.index[change.argmax()],reversals=sum(d[1:]*d[0]<0),min_BF=b[1:].min(),max_BF=b[1:].max(),category_changes=sum(category(b[1:])!=category(b[0])))

def run():
    data=pd.read_csv(source/'outcomes.csv')
    main=data[data.level.isin(['20','spectral','FC'])]
    maxt(main[main.domain!='global_FC'])
    fc=wide(main[main.domain=='global_FC'])
    global_tests(fc.reindex(columns=pd.MultiIndex.from_product([['aec','dwpli'],bands,['brain'],['global_FC']],names=K)))
    rows=[]
    for level,d in data[data.level.isin(['20','spectral','FC','AUC'])].groupby('level'):
        for key,s in wide(d).items():
            rows.append(dict(zip(K,key),level=level,**loo(s)))
    pd.DataFrame(rows).to_csv('influence.csv',index=False)
if __name__=='__main__':run()
