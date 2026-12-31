"""Compare a reproduction with the archived paper tables (read-only)."""
import sys
from pathlib import Path
import pandas as pd

old,new=map(Path,sys.argv[1:])
def compare(name,key,cols=None):
    a,b=[pd.read_csv(p/name) for p in (old,new)]
    if name.endswith('/NBS.csv'):
        b=b[b.threshold.isin(a.threshold)]
    def ordered(x):
        if cols:
            x=x[cols.split()]
        return x.sort_values(key.split()).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(a),ordered(b),check_dtype=False,check_like=True,atol=1e-9,rtol=1e-8)
    print(name,len(a),"OK")

for table,key in [('comparisons','family feature'),('between_bootstrap','measure band'),('PSD_bins','network Hz'),('PSD_clusters','network start'),('NBS','con band threshold edges parcels positive p')]:
    if table=='NBS':
        compare('03_Group_level/NBS.csv',key,'con band threshold edges parcels positive p minimum_p test_fdr')
    else:
        compare('03_Group_level/'+table+'.csv',key)
for table,key in [('outcomes','sid level'),('effects','level'),('maxT','family'),('adjustments','level model'),('influence','level'),('null_comparisons','null_stat')]:
    compare('04_Sensitivity_analyses/'+table+'.csv',key+' measure band network metric')
compare('05_Regression/results.csv','feature')
compare('03_Group_level/qc.csv','subject')
compare('04_Sensitivity_analyses/global_tests.csv','test')
compare('04_Sensitivity_analyses/robustness.csv','measure band network metric')
compare('04_Sensitivity_analyses/amplifier_sensitivity/efficiency_comparisons.csv','measure band network metric')
ref=pd.read_csv(old/'03_Group_level/NBS_threshold_2p5/comparison.csv')
new_nbs=pd.read_csv(new/'03_Group_level/NBS_thresholds.csv')
def sorted_tests(x):
    return x.sort_values(['measure','band']).reset_index(drop=True)
for threshold in [2.5,3.,3.5,4.]:
    pd.testing.assert_frame_equal(sorted_tests(ref[ref.threshold==threshold]),sorted_tests(new_nbs[new_nbs.threshold==threshold]),check_dtype=False)
    print("NBS",threshold,"OK")
figures=new/'06_Figures'
if figures.exists():
    import xml.etree.ElementTree as ET
    from PIL import Image
    pairs=list(figures.rglob('*.png'))
    assert pairs and len(pairs)==len(list(figures.rglob('*.svg')))
    for png in pairs:
        with Image.open(png) as image:
            image.verify()
        ET.parse(png.with_suffix('.svg'))
    print(len(pairs),'PNG/SVG pairs OK')
