import os,json,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path,connected_components
from scipy import integrate
from config import ARCHIVE, CODE, PRE, PREPROCESS_DIR, RAW, S as sensitivity, SOURCE_DIR, load_subject_info

cfg=json.loads((CODE/'settings.json').read_text())
bands=['Theta','Alpha','Beta','Gamma']
nets='Vis SomMot DorsAttn SalVentAttn Limbic Cont Default'.split()
density=np.array(cfg['densities'])
def complete(x):
    assert np.isfinite(x).all() and not x.diagonal().any()
    if not x[np.tril_indices(len(x),-1)].any() or not x[np.triu_indices(len(x),1)].any():x=x+x.T
    assert np.array_equal(x,x.T)
    return x
def rank(x,within):
    i,j=np.triu_indices(len(x),1);v=x[i,j]
    order=np.argsort(-v,kind='stable') if within else np.argsort(v,kind='stable')[::-1]
    for d in density:
        k=int(np.floor(len(v)*d));sel=order[:k]
        a=np.zeros_like(x,dtype=np.uint8);a[i[sel],j[sel]]=1
        yield d,a+a.T,v[sel].min(),(v==v[sel].min()).sum(),v[order[k]]==v[sel].min(),(v[sel]<=0).sum()
def metrics(a):
    deg=a.sum(0,dtype=float)
    c=((a@a)*a).sum(0)/np.maximum(1,deg*(deg-1))
    path=shortest_path(a,unweighted=True,method='FW')
    np.fill_diagonal(path,np.inf)
    return c.mean() if deg.max()>=2 else np.nan,(1/path).sum()/(len(a)*(len(a)-1))

def participants():
    if ARCHIVE:
        group=ARCHIVE/'03_Group_level'
        old=ARCHIVE/'04_Sensitivity_analyses'
        q=pd.read_csv(group/'qc.csv')
        order=pd.read_csv(group/'participants.csv').subject
        m=pd.read_csv(old/'participants.csv').set_index('sid').loc[order]
        pain=pd.read_csv(group/'PRE_efficiency_pain.csv',usecols=['sid','pain_baseline','pain_6m']).set_index('sid')
        audit=pd.read_csv(old/'amplifier_sensitivity/device_audit.csv')
    else:
        q=pd.read_csv(PREPROCESS_DIR/'process_stats_ncbp.csv')
        info=load_subject_info().sort_values('analysis_group',ascending=False).set_index('subject')
        m=info[['analysis_group','n_epochs_after_autoreject','age','sex']].copy()
        m['T']=info.chroncity_class_6m.astype(int)
        pain=info[['pain','pain_6m']].rename(columns={'pain':'pain_baseline'})
        audit=m[['analysis_group']].rename_axis('sid').reset_index()
        def manufacturer(s):
            path=RAW/s/'ses-pre'/'eeg'/f'{s}_ses-pre_task-rest_eeg.json'
            return json.loads(path.read_text(encoding='utf-8-sig'))['Manufacturer']
        audit['manufacturer']=audit.sid.map(manufacturer)
    assert m.index.is_unique and (m['T'].sum(),len(m))==(29,72)
    assert m['T'].is_monotonic_decreasing and m['T'].eq(m.analysis_group.eq('NCBP_trans')).all()
    q=q.set_index('subject',verify_integrity=True)
    np.testing.assert_array_equal(q.loc[m.index].n_epochs_after_autoreject,m.n_epochs_after_autoreject)
    q.loc[m.index].to_csv(PRE/'qc.csv',index_label='subject')
    q.loc[~q.index.isin(m.index),['n_epochs_after_autoreject']].to_csv('exclusions.csv')
    m[['analysis_group','n_epochs_after_autoreject']].to_csv(PRE/'participants.csv',index_label='subject')
    m=m.sort_index()
    m.to_csv('participants.csv',index_label='sid')
    Path('amplifier_sensitivity').mkdir(exist_ok=True)
    audit.to_csv('amplifier_sensitivity/device_audit.csv',index=False)
    return m,pain.loc[m.index].assign(group=np.where(m['T']==1,'T','NT'))

def prepare(ids):
    mats=[];meta=[];graph=[];fc=[];audit=[];seen=set();labels=None
    for s,c,b in itertools.product(ids,['aec','dwpli'],bands):
        f=SOURCE_DIR/s/f'{s}_{c}_matrix_{b}.csv'
        x=pd.read_csv(f,index_col=0)
        if labels is None:
            labels=x.index
            loc=labels.str.split('_').str[2]
            assert labels.is_unique and len(labels)==100 and set(loc)==set(nets) and sum(loc=='Limbic')==5
            ix={net:np.flatnonzero(loc==net) for net in nets}
            pd.DataFrame(dict(parcel=labels,network=loc)).to_csv('atlas.csv',index=False)
        assert x.index.equals(labels) and x.columns.equals(labels)
        a=complete(x.values)
        digest=hashlib.sha256(a.tobytes()).hexdigest()
        assert digest not in seen
        seen.add(digest)
        v=a[np.triu_indices(100,1)]
        keys=dict(sid=s,measure=c,band=b)
        blocks=[]
        for l,r in itertools.combinations_with_replacement(nets,2):
            vals=a[np.ix_(ix[l],ix[r])]
            vals=vals[np.triu_indices(len(vals),1)] if l==r else vals.ravel()
            blocks.append((len(vals),vals.mean()))
            fc.append(dict(**keys,network=l if l==r else l+'__'+r,edges=len(vals),fc=vals.mean()))
        err=sum(i*j for i,j in blocks)/4950-v.mean()
        assert abs(err)<1e-12 and sum(i for i,j in blocks)==4950
        audit.append(dict(**keys,path=str(f),matrix_hash=digest,negative=(v<0).sum(),min=v.min(),max=v.max(),block_error=err))
        fc.append(dict(**keys,network='brain',edges=4950,fc=v.mean()))
        for net in ['brain']+[l for l in nets if l!='Limbic']:
            sub=a if net=='brain' else a[np.ix_(ix[net],ix[net])]
            n=len(sub);prev=None
            for d,y,cut,ties,split,nonpos in rank(sub,net!='brain'):
                count,lab=connected_components(y)
                cl,ef=metrics(y)
                if nonpos:cl=ef=np.nan
                row=dict(**keys,network=net,clustering=cl,efficiency=ef)
                if d==.2:
                    assert not nonpos
                    mats.append(np.pad(y,((0,100-n),(0,100-n))))
                    meta.append(dict(graph_id=len(meta),**row,n=n))
                possible=n*(n-1)//2;k=int(y.sum()/2)
                graph.append(dict(**row,density=d,possible=possible,retained=k,actual=k/possible,unexpected=k!=int(d*possible) or nonpos>0,ties=ties,split=split,cutoff=cut,nonpositive=nonpos,isolates=sum(y.sum(0)==0),components=count,largest=np.bincount(lab).max()/n,identical=np.array_equal(prev,y),triangle_impossible=k<3 or y.sum(0).max()<2))
                prev=y
    for name,rows in [('density',graph),('fc',fc),('matrix_audit',audit),('graphs',meta)]:pd.DataFrame(rows).to_csv(name+'.csv',index=False)
    np.savez('graphs.npz',adj=np.stack(mats),n=pd.DataFrame(meta).n.to_numpy())
    print(len(audit),len(meta),pd.DataFrame(graph).isna().sum(),pd.DataFrame(graph).nonpositive.sum())

def assemble(m,pain):
    spec_rows=[]
    spectra=[]
    for sid in m.index:
        prefix=SOURCE_DIR/sid
        spec_rows.append(pd.read_csv(prefix/f'{sid}_source_fooof_roi.csv').assign(sid=sid))
        psd=pd.read_csv(prefix/f'{sid}_source_psd_roi_interp.csv')
        psd['frequency']=psd.frequency.round(6)
        spectra.append(psd.melt(id_vars='frequency',var_name='roi',value_name='psd').assign(subject=sid))
    pd.concat(spectra).to_csv(PRE/'psd.csv',index=False)
    S=['sid','measure','band','network','metric']
    d=pd.read_csv('density.csv').melt(id_vars=S[:-1]+['density'],value_vars=['clustering','efficiency'],var_name='metric')
    d.metric=np.where(d.network=='brain','global_','within_network_')+d.metric
    w=d.pivot(index=S,columns='density',values='value')[density]
    a=w.reset_index()[S].assign(value=auc(w.values),level='AUC')
    a[a.value.isna()].to_csv('missing_profiles.csv',index=False)
    d['level']=d.density.map(lambda x:str(round(100*x)))
    f=pd.read_csv('fc.csv')
    f['metric']=np.select([f.network=='brain',f.network.str.contains('__')],['global_FC','mean_between_connectivity'],'mean_within_connectivity')
    f=f.rename(columns={'fc':'value'}).assign(level='FC')
    o=pd.concat(spec_rows)
    atlas=pd.read_csv('atlas.csv').set_index('parcel').network
    o['network']=o.roi.map(atlas)
    assert not o.network.isna().any() and not o.duplicated(['sid','roi']).any() and len(o)==7200
    spec=['offset','exponent','alpha_pw']
    u=o.groupby(['sid','network'])[spec].mean().add_suffix('_mean').reset_index().melt(id_vars=['sid','network'],var_name='metric').assign(level='spectral',measure='FOOOF',band='all')
    data=pd.concat([d,a,f,u],ignore_index=True)[S+['level','value']]

    data['domain']=np.select([data.level=='spectral',data.metric=='global_FC',data.metric=='mean_between_connectivity',data.metric=='mean_within_connectivity',data.network=='brain'],['FOOOF','global_FC','between_FC','within_FC','whole'],'within_topology')
    data.to_csv('outcomes.csv',index=False)
    e=d[(d.level=='20') & d.metric.str.endswith('efficiency')].copy()
    e['name']='PRE_efficiency_'+e.measure+'_'+e.band+'_'+e.network
    pain.join(e.pivot(index='sid',columns='name',values='value')).to_csv(PRE/'PRE_efficiency_pain.csv',index_label='sid')

def auc(a):
    return integrate.trapezoid(a,x=density,axis=-1)/.2

if __name__=='__main__':
    PRE.mkdir(exist_ok=True,parents=True)
    sensitivity.mkdir(exist_ok=True,parents=True)
    os.chdir(sensitivity)
    Path('config.json').write_text(json.dumps(cfg,indent=2))
    m,pain=participants()
    prepare(m.index)
    assemble(m,pain)
