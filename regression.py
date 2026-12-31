"""One adjusted pain model, applied separately to each selected EEG feature."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import t

from config import ROOT as root
s = root/'04_Sensitivity_analyses'
out = root/'05_Regression'
out.mkdir(parents=True,exist_ok=True)
people = pd.read_csv(s/'participants.csv', usecols=['sid', 'age', 'sex'])
pain = pd.read_csv(root/'03_Group_level/PRE_efficiency_pain.csv')
people = people.merge(pain[['sid','pain_baseline','pain_6m']], validate='1:1')
features = pd.read_csv(s/'highlighted.csv')
results, points, lines = [], [], []
for r in features.itertuples():
    name = f'{r.network} {r.band} ' + ('AEC' if r.measure=='aec' else 'dWPLI')
    col = f'PRE_efficiency_{r.measure}_{r.band}_{r.network}'
    d = people.merge(pain[['sid',col]],validate='1:1').dropna(subset=['age','sex','pain_baseline','pain_6m',col])
    d['z'] = (d[col]-d[col].mean())/d[col].std(ddof=1)
    fit = smf.ols('pain_6m ~ pain_baseline + age + C(sex) + z', d,
                  missing='raise').fit(cov_type='HC3', use_t=True)
    if fit.model.rank != len(fit.params):
        raise ValueError(f'Rank-deficient regression: {name}')
    # Extra sum of squares for z from the full design, not the HC3 covariance.
    extra_ss = fit.params.z**2 / fit.normalized_cov_params.loc['z', 'z']
    delta = extra_ss / fit.centered_tss
    low,high = fit.conf_int().loc['z']
    results.append(dict(feature=name,n=len(d),beta=fit.params.z,se=fit.bse.z,low=low,high=high,
                        p=fit.pvalues.z,base_R2=fit.rsquared-delta,R2=fit.rsquared,delta=delta,
                        partial=extra_ss/(fit.ssr+extra_ss)))
    mean = fit.model.exog.mean(axis=0)
    points.append(pd.DataFrame(dict(feature=name,z=d.z,adjusted=fit.resid+mean@fit.params+d.z*fit.params.z)))
    x = np.tile(mean,(100,1))
    x[:,-1] = np.linspace(d.z.min(),d.z.max(),100)
    y = x@fit.params
    radius = t.ppf(.975,fit.df_resid)*np.sqrt(np.diag(x@fit.cov_params().values@x.T))
    lines.append(pd.DataFrame(dict(feature=name,z=x[:,-1],fit=y,low=y-radius,high=y+radius)))
table = pd.DataFrame(results)
table['q'] = multipletests(table.p,method='fdr_bh')[1]
table.to_csv(out/'results.csv',index=False)
pd.concat(points).to_csv(out/'points.csv',index=False)
pd.concat(lines).to_csv(out/'lines.csv',index=False)
print(table.to_string(index=False))
