"""Covariate adjustments and degree-preserving network comparisons."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .effect_sizes import K, P, source, summarize, wide

def model(y,cov):
    frame=pd.concat([y.rename('y'),P['T'],cov],axis=1).dropna()
    t=frame['T'].values
    x=frame[cov.columns].values
    width=np.minimum(x[t==0].max(0),x[t==1].max(0))-np.maximum(x[t==0].min(0),x[t==1].min(0))
    X=np.column_stack([np.ones(len(t)),t,x-x.mean(0)])
    result=dict(n_T=t.sum(),n_NT=len(t)-t.sum(),rank=np.linalg.matrix_rank(X),overlap=bool((width>=0).all()),min_overlap=width.min())
    if result['rank']!=X.shape[1]:return result
    for name,z in [('raw',X[:,:2]),('adjusted',X)]:
        fit=sm.OLS(frame.y.values,z).fit(cov_type='HC3',use_t=True)
        lo,hi=fit.conf_int()[1]
        result.update({name:fit.params[1],name+'_lo':lo,name+'_hi':hi})
    inf=fit.get_influence()
    result.update(change=result['adjusted']-result['raw'],max_abs_resid=abs(inf.resid_studentized_internal).max(),max_cook=inf.cooks_distance[0].max(),leverage=inf.hat_matrix_diag.max(),max_VIF=np.diag(np.linalg.inv(np.corrcoef(X[:,1:].T))).max())
    return result
def adjust():
    data=pd.read_csv(source/'outcomes.csv')
    fc=pd.read_csv(source/'fc.csv').pivot(index='sid',columns=K[:3],values='fc')
    assert set(P.sex)=={1,2}
    cov=pd.DataFrame(dict(age=P.age,sex2=P.sex-1))
    rows=[]
    for level,d in data[data.level.isin(['20','spectral','FC','AUC'])].groupby('level'):
        for key,y in wide(d).items():
            keys=dict(zip(K,key),level=level)
            rows.append(dict(**keys,model='demographic',**model(y,cov)))
            if level not in ['20','AUC']:continue
            for net in dict.fromkeys(['brain',key[2]]):
                rows.append(dict(**keys,model='global' if net=='brain' else 'local',**model(y,fc[(*key[:2],net)].rename('strength').to_frame())))
    pd.DataFrame(rows).to_csv('adjustments.csv',index=False)
def null_summary():
    graphs=pd.read_csv(source/'graphs.csv')
    x=graphs.merge(pd.read_csv(source/'null_subjects.csv'),on='graph_id',validate='1:1',suffixes=('','_check'))
    assert len(x)==4032
    results=[]
    for metric in ['clustering','efficiency']:
        np.testing.assert_allclose(x[metric],x[metric+'_check'])
        x['metric']=np.where(x.network=='brain','global_','within_network_')+metric
        for field in ['delta','z']:
            a=wide(x.assign(value=x[metric+'_'+field].where(x.mixing_ok)))
            orig=wide(x.assign(value=x[metric])).where(a.notna())
            r=summarize(a,False).join(summarize(orig,False).add_prefix('matched_'))
            results.append(r.assign(null_stat=field))
    pd.concat(results).to_csv('null_comparisons.csv')
if __name__=='__main__':
    adjust()
    null_summary()
