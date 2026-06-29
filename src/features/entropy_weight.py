import numpy as np
def entropy_weights(X, eps=1e-12):
    X=np.asarray(X,float); X=np.maximum(X,0); P=X/(X.sum(axis=0,keepdims=True)+eps)
    k=1/np.log(max(X.shape[0],2)); e=-k*np.sum(P*np.log(P+eps),axis=0); d=1-e
    return d/(d.sum()+eps)
