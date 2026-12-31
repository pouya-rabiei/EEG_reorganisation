"""PRE: device distribution and sensitivity of the five selected T-NT differences."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

from config import ROOT as root
s = root / '04_Sensitivity_analyses'
out = s / 'amplifier_sensitivity'
out.mkdir(parents=True,exist_ok=True)
p = pd.read_csv(s/"participants.csv").rename(columns={"T":"transition"})
assert p.sid.is_unique and p.transition.value_counts().to_dict()=={1:29,0:43}
assert (p.transition == p.analysis_group.eq("NCBP_trans")).all()
audit=pd.read_csv(s/'amplifier_sensitivity/device_audit.csv')
p=p.merge(audit,on=['sid','analysis_group'],validate='1:1')
assert len(p)==72
assert set(p.manufacturer)=={"Brain Products","EGI"}
counts = pd.crosstab(p.transition,p.manufacturer).loc[[1,0],["Brain Products","EGI"]]
odds,prob = fisher_exact(counts.to_numpy(),alternative="two-sided")
print(counts,odds,prob)
counts.assign(percent_BP=100*counts["Brain Products"]/counts.sum(axis=1),OR_T_vs_NT=odds,
              fisher_two_sided=prob).to_csv(out/"device_counts.csv")
p[["sid","analysis_group","manufacturer"]].to_csv(out/"device_audit.csv",index=False)
sel = pd.read_csv(s/"effects.csv").query("domain=='within_topology' and level=='20' and BF10>=3")
assert len(sel)==5 and sel.metric.eq("within_network_efficiency").all()
keys=["domain","level","measure","network","band","metric"]
data=pd.read_csv(s/"outcomes.csv").merge(sel[keys],on=keys,validate="many_to_one")
rows=[]
for key,df in data.groupby(keys):
    ref=sel.loc[(sel[keys]==list(key)).all(axis=1)].iloc[0]
    d=p.merge(df,on="sid",validate="1:1")
    assert len(d)==72 and np.isfinite(d.value).all()
    row=dict(zip(keys,key),selection_BF10=ref.BF10,n=len(d))
    for tag,extra in [("raw",""),("adjusted"," + C(manufacturer)")]:
        fit=ols("value ~ transition"+extra,d).fit(cov_type="HC3",use_t=True)
        lo,hi=fit.conf_int().loc["transition"]
        for col,v in zip(["diff","lo","hi","se","p"],[fit.params.transition,lo,hi,fit.bse.transition,fit.pvalues.transition]):
            row[tag+"_"+col]=v
    np.testing.assert_allclose(row["raw_diff"],ref["diff"])
    residuals=d.transition-d.groupby("manufacturer").transition.transform("mean")
    np.testing.assert_allclose(residuals@d.value/(residuals@residuals),row["adjusted_diff"])
    row["change_magnitude_pct"]=100*(abs(row["adjusted_diff"]/row["raw_diff"])-1)
    rows.append(row)
result=pd.DataFrame(rows)
assert len(result)==5
for tag in ["raw","adjusted"]:
    result[tag+"_q"]=multipletests(result[tag+"_p"],method="fdr_bh")[1]
result.to_csv(out/"efficiency_comparisons.csv",index=False)
print(result.drop(columns=["domain","metric","level"]).round(6).to_string(index=False))
