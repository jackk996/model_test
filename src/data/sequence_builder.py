import numpy as np, pandas as pd
def build_sequences(df, feature_cols, window_size=6):
    X=[]; y=[]; meta=[]; work=df.copy(); work['month']=pd.to_datetime(work['month']).dt.to_period('M')
    for (p,s),g in work.sort_values('month').groupby(['project_id','subsystem_id']):
        g=g.reset_index(drop=True); months=list(g['month'])
        for end in range(window_size-1, len(g)-1):
            win=months[end-window_size+1:end+1]; target=months[end+1]
            if list(pd.period_range(win[0], target, freq='M')) != win+[target]: continue
            X.append(g.loc[end-window_size+1:end, feature_cols].to_numpy(float)); y.append([float(g.loc[end+1,'risk_score'])])
            meta.append({'project_id':p,'subsystem_id':s,'input_months':[str(m) for m in win],'target_month':str(target)})
    return np.asarray(X,float), np.asarray(y,float), meta
