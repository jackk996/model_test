import numpy as np
def regression_metrics(y_true,y_pred,epsilon=1e-8):
    y=np.ravel(y_true); p=np.ravel(y_pred); err=p-y; rmse=float(np.sqrt(np.mean(err**2))); mae=float(np.mean(np.abs(err)))
    safe=float(np.mean(np.abs(err)/np.maximum(np.abs(y),epsilon))*100); mask=np.abs(y)>epsilon; nonzero=float(np.mean(np.abs(err[mask])/np.abs(y[mask]))*100) if mask.any() else float('nan')
    ss_res=np.sum(err**2); ss_tot=np.sum((y-y.mean())**2); r2=float(1-ss_res/ss_tot) if ss_tot else float('nan'); pear=float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.std(y) and np.std(p) else float('nan')
    return {'RMSE':rmse,'MAE':mae,'safe_MAPE':safe,'nonzero_MAPE':nonzero,'R2':r2,'Pearson':pear,'n':int(len(y)),'pred_mean':float(np.mean(p)),'pred_std':float(np.std(p))}
