from pathlib import Path
import numpy as np, pandas as pd, pingouin as pg
from scipy import stats
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from config import PRE as dest, S, SOURCE_DIR
from scipy.interpolate import CubicSpline
from itertools import product
def fdr(p):return multipletests(p,method='fdr_bh')[1]
def perm(y,n,b):
    m=len(y)-n
    x=y-y.mean(0)
    w=np.empty((b+1,n+m))
    w[0]=np.arange(n+m)<n
    w[1:]=rng.permuted(np.broadcast_to(w[0],(b,n+m)),axis=1)
    d=(w@x)*(1/n+1/m)
    t=d/np.sqrt(((x*x).sum(0)*(1/n+1/m)-d*d)/(n+m-2))
    assert np.allclose(t[0],stats.ttest_ind(y[:n],y[n:]).statistic)
    return t
def bf(t,n,m,r=.707):return pg.bayesfactor_ttest(float(t),int(n),int(m),r=r)
def boot(y):
    z=y-y.mean(1,keepdims=True)
    a,b=z[:N],z[N:]
    obs=np.linalg.norm(a.mean(0)-b.mean(0))**2
    def wild(x):
        return rng.choice([-1.,1.],(5000,len(x)))@(x-x.mean(0))/np.sqrt(len(x)*(len(x)-1))
    return (1+((np.linalg.norm(wild(a)-wild(b),axis=1)**2)>=obs).sum())/5001
def scalar():
    rows=[];boots=[]
    def test(y,label,family):
        x=y.reindex(ids).to_numpy(float)
        a,b=[v[np.isfinite(v)] for v in (x[:N],x[N:])]
        n,m=len(a),len(b)
        t=perm(np.r_[a,b],n,10000)
        p=(1+(abs(t[1:])>=abs(t[0])-1e-12).sum())/10001
        w=stats.ttest_ind(a,b,equal_var=False)
        lo,hi=w.confidence_interval()
        rows.append([family,label,n,m,a.mean(),b.mean(),a.mean()-b.mean(),lo,hi,t[0],t[0]*np.sqrt(1/n+1/m)*(1-3/(4*(n+m)-9)),p,w.pvalue,bf(t[0],n,m),bf(t[0],n,m,.354),bf(t[0],n,m,1)])
    for c in ['n_bad_chans','n_removed_icas_total','n_epochs_dropped','n_epochs_after_autoreject']:test(qc[c],c,'QC')

    data=pd.read_csv(S/'outcomes.csv')
    data=data[data.level.isin(['spectral','20','FC'])]
    for domain,metrics in [
        ('FOOOF',['offset_mean','exponent_mean','alpha_pw_mean']),
        ('whole',['global_clustering','global_efficiency']),
        ('within_topology',['within_network_clustering','within_network_efficiency']),
        ('within_FC',['mean_within_connectivity']),
        ('between_FC',['mean_between_connectivity'])]:
        for (con,band),h in data[data.domain==domain].groupby(['measure','band']):
            for c in metrics:
                y=h[h.metric==c].pivot(index='sid',columns='network',values='value').loc[ids]
                if domain=='between_FC':
                    assert y.shape[1]==21 and y.notna().all().all()
                    boots.append([con,band,boot(y.values)])
                for l in y:test(y[l],band+' '+l,con+' '+c)
    r=pd.DataFrame(rows,columns='family feature n_T n_NT mean_T mean_NT diff ci_lo ci_hi t g p p_welch BF10 BF_narrow BF_wide'.split())
    for p in ['p','p_welch']:r[p+'_fdr']=r.groupby('family')[p].transform(fdr)
    assert len(r)==361
    r.to_csv(dest/'comparisons.csv',index=False)
    b=pd.DataFrame(boots,columns=['measure','band','p'])
    b['fdr']=b.groupby('measure').p.transform(fdr)
    b.to_csv(dest/'between_bootstrap.csv',index=False)
    print(dest,len(r),flush=True)
def bfs(t):
    grid=np.arange(0,max(abs(t))+.04,.02)
    est=np.exp(CubicSpline(grid,np.log([bf(x,n,m) for x in grid]))(abs(t)))
    for i in [0,np.argmax(abs(t)),len(t)//2]:
        assert np.isclose(est[i],bf(t[i],n,m),rtol=1e-5)
    return est

def clusters(x):
    for sign in [1,-1]:
        z=sign*x
        for l,h in np.flatnonzero(np.diff(np.r_[False,z>cut,False])).reshape(-1,2):
            yield l,h,z[l:h].sum(),sign
def psd():
    d=pd.read_csv(dest/'psd.csv')
    d['net']=d.roi.str.split('_').str[2]
    assert not d.duplicated(['subject','roi','frequency']).any()
    rows=[];bins=[]
    for net,h in d.groupby('net'):
        w=h.groupby(['subject','frequency']).psd.mean().unstack().loc[ids,1:45]
        assert w.notna().all().all() and w.min().min()>0
        y=np.log10(w.values)
        t=perm(y,n,5000)
        freq=w.columns.to_numpy()
        bins.append(pd.DataFrame(dict(network=net,Hz=freq,t=t[0],diff=y[:n].mean(0)-y[n:].mean(0),BF10=bfs(t[0]))))
        null=np.array([max((c[2] for c in clusters(x)),default=0) for x in t[1:]])
        obs=list(clusters(t[0]))
        if not obs:rows.append([net,None,None,0,1])
        for l,h,mass,sign in obs:rows.append([net,freq[l],freq[h-1],mass*sign,(1+(null>=mass).sum())/5001])
    pd.concat(bins).to_csv(dest/'PSD_bins.csv',index=False)
    r=pd.DataFrame(rows,columns='network start end signed_mass p'.split())
    q=r.groupby('network').p.min()
    assert len(q)==7
    r['network_fdr']=r.network.map(pd.Series(fdr(q),index=q.index))
    r.to_csv(dest/'PSD_clusters.csv',index=False)
    print('PSD',dest,flush=True)


I,J=np.triu_indices(100,1)
def components(x):
    groups={}
    for e in x:
        i,j=I[e],J[e]
        u=groups.get(i,{i});v=groups.get(j,{j})
        if u is not v:
            if len(v)>len(u):u,v=v,u
            u.update(v)
            for k in v:groups[k]=u
            groups[i]=groups[j]=u
    edges={}
    for e in x:edges.setdefault(id(groups[I[e]]),[]).append(e)
    return list(edges.values())

def nbs():
    rows=[];ref=None
    for con,band in product(['aec','dwpli'],['Theta','Alpha','Beta','Gamma']):
        values=[]
        for s in ids:
            x=pd.read_csv(SOURCE_DIR/s/f'{s}_{con}_matrix_{band}.csv',index_col=0)
            if ref is None:ref=x.index
            assert x.index.equals(ref) and x.columns.equals(ref) and x.shape==(100,100) and np.allclose(x,x.T)
            values.append(x.values[I,J])
        y=np.array(values)
        rng=np.random.RandomState(42)
        w=np.zeros((5001,n+m));w[0,:n]=1
        for v in w[1:]:v[rng.permutation(n+m)[:n]]=1
        z=y-y.mean(0)
        d=w@z*(1/n+1/m)
        t=d/np.sqrt(((z*z).sum(0)*(1/n+1/m)-d*d)/(n+m-2))
        assert np.allclose(t[0],stats.ttest_ind(y[:n],y[n:]).statistic)
        edge=pd.DataFrame(dict(parcel1=ref[I],parcel2=ref[J],diff=d[0],t=t[0],BF10=bfs(t[0])))
        for th in [2.5,3.,3.5,4.]:
            null=np.array([max(map(len,components(np.flatnonzero(abs(v)>th))),default=0) for v in t[1:]])
            obs=components(np.flatnonzero(abs(t[0])>th))
            lab=np.zeros(len(I),int)
            if not obs:rows.append([con,band,th,0,0,0,0,1])
            for k,e in enumerate(obs,1):
                lab[e]=k
                rows.append([con,band,th,k,len(e),len(set(I[e])|set(J[e])),(t[0,e]>0).sum(),(null>=len(e)).mean()])
            edge[str(th)]=lab
        edge.to_csv(dest/f'edges_{con}_{band}.csv',index=False)
        print(dest,con,band,flush=True)
        del t,d
    r=pd.DataFrame(rows,columns='con band threshold component edges parcels positive p'.split())
    q=r.groupby(['threshold','con','band']).p.min().rename('minimum_p').reset_index()
    q['test_fdr']=q.groupby('threshold').minimum_p.transform(fdr)
    r=r.merge(q)
    r.to_csv(dest/'NBS.csv',index=False)
    report=[]
    for (th,c,b),part in r.groupby(['threshold','con','band']):
        top=part.loc[part.edges.idxmax()]
        report.append([th,c,b,part.component.max(),part.edges.sum(),top.edges,top.parcels,
                       top.positive,top.edges-top.positive,top.minimum_p,top.test_fdr])
    pd.DataFrame(report,columns='threshold measure band components all_edges largest_edges largest_parcels positive negative p_NBS p_FDR'.split()).to_csv(dest/'NBS_thresholds.csv',index=False)


if __name__=='__main__':
    import sys
    meta=pd.read_csv(dest/'participants.csv',index_col=0)
    ids=meta.index
    n=N=int((meta.analysis_group=='NCBP_trans').sum())
    m=len(ids)-n
    qc=pd.read_csv(dest/'qc.csv',index_col=0).loc[ids]
    cut=stats.t.ppf(.975,n+m-2)
    for step in [scalar,psd,nbs]:
        if not sys.argv[1:] or step.__name__ in sys.argv[1:]:
            rng=np.random.default_rng(42)
            step()
