"""Summarize robustness and select efficiency measures for follow-up."""
import os

import pandas as pd

from utils.effect_sizes import K, source

os.chdir(source)
def read(f):return pd.read_csv(f+'.csv').set_index(K)
e=read('effects')
d=e[e.level.isin(['10','15','20','25','30','AUC'])]
r=d[d.level=='20'][['diff','g','BF10','g_low','g_high']].copy()
for level,z in d.groupby('level'):
    r=r.join(z[['diff','g','BF10','g_low','g_high']].add_suffix('_'+level))
r['density_reversals']=sum((r['g_'+l]*r.g<0).astype(int) for l in ['10','15','25','30'])
r['attenuation_auc']=abs(r.g)-abs(r.g_AUC)
a=read('adjustments')
for name,z in a[a.level=='20'].groupby('model'):
    r=r.join(z[['adjusted','adjusted_lo','adjusted_hi','change']].add_prefix(name+'_'))
m=read('maxT')
for label,mask in [('all',m.family=='all'),('domain',m.family!='all')]:
    r=r.join(m[mask][['p_maxT','wild_maxT']].add_prefix(label+'_'))
l=read('influence')
r=r.join(l[l.level=='20'][['min_g','max_g','min_BF','max_BF','reversals','category_changes']])
u=read('null_comparisons')
for field,z in u.groupby('null_stat'):
    r=r.join(z[['n_T','n_NT','g','g_low','g_high','matched_g']].add_prefix(field+'_'))
assert len(r)==112
r.to_csv('robustness.csv')
h=r.reset_index()
h=h[(h.metric=='within_network_efficiency') & (h.BF10>=3)]
h.to_csv('highlighted.csv',index=False)
