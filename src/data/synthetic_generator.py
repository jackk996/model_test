import numpy as np, pandas as pd
from .schema import INDICATOR_COLUMNS
def generate_synthetic_data(projects=2, subsystems=3, start='2020-01', periods=24, seed=1):
    rng=np.random.default_rng(seed); rows=[]; months=pd.period_range(start, periods=periods, freq='M')
    for p in range(projects):
      for s in range(subsystems):
        latent=0.2+0.05*p+0.03*s
        for i,m in enumerate(months):
          vals=np.clip(rng.normal(latent+0.003*i,0.12,len(INDICATOR_COLUMNS)),0,1); vals[6]=1-vals[6]
          risk=np.clip(0.55*np.mean(np.r_[vals[:4],1-vals[6],vals[16:]])+rng.normal(0,.03),0,1)
          rows.append({'project_id':f'P{p+1:02d}','subsystem_id':f'S{s+1:02d}','month':str(m),'risk_score':risk, **dict(zip(INDICATOR_COLUMNS, vals)), 'data_label':'synthetic_demo'})
    return pd.DataFrame(rows)
