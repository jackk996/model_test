import pickle, numpy as np, pandas as pd
from .entropy_weight import entropy_weights
class TemporalWeightedPCA:
    def __init__(self, alpha=0.03, n_components=None, explained_variance_threshold=.85):
        self.alpha=alpha; self.n_components=n_components; self.explained_variance_threshold=explained_variance_threshold
    def fit(self,X,timestamps):
        X=np.asarray(X,float); t=pd.to_datetime(timestamps).astype('int64')//10**9; dt=(t.max()-t)/(30*24*3600); w=np.exp(-self.alpha*dt); w=w/(w.sum())
        self.mean_=(w[:,None]*X).sum(0); Xc=X-self.mean_; S=(w[:,None]*Xc).T@Xc
        vals,vecs=np.linalg.eigh(S); idx=np.argsort(vals)[::-1]; vals=vals[idx]; vecs=vecs[:,idx]
        ratio=vals/(vals.sum() if vals.sum()>0 else 1); cum=np.cumsum(ratio)
        m=self.n_components or int(np.searchsorted(cum,self.explained_variance_threshold)+1)
        self.n_components_=min(m,X.shape[1]); self.eigenvalues_=vals; self.explained_variance_ratio_=ratio; self.components_=vecs[:,:self.n_components_]
        self.entropy_weights_=entropy_weights(X); denom=(self.components_**2).sum(0); self.gamma_=(self.entropy_weights_[:,None]*(self.components_**2)).sum(0)/np.where(denom==0,1,denom)
        return self
    def transform(self,X): return (np.asarray(X,float)-self.mean_)@self.components_@np.diag(self.gamma_)
    def fit_transform(self,X,timestamps): return self.fit(X,timestamps).transform(X)
    def inverse_transform(self,Z): return np.asarray(Z)@np.linalg.pinv(self.components_@np.diag(self.gamma_))+self.mean_
    def get_loadings(self): return self.components_
    def get_explained_variance_ratio(self): return self.explained_variance_ratio_[:self.n_components_]
    def save(self,path): pickle.dump(self,open(path,'wb'))
    @classmethod
    def load(cls,path): return pickle.load(open(path,'rb'))
