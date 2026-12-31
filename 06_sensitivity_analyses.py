"""Estimate group effects and run the sensitivity analyses."""
import os

import pandas as pd

from utils.effect_sizes import K, source, summarize, wide
from utils import adjustments, inference


if __name__ == "__main__":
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
    adjustments.adjust()
    adjustments.null_summary()
