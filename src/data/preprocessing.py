import numpy as np, pandas as pd
from .schema import INDICATOR_COLUMNS, INDICATOR_METADATA
class IndicatorPreprocessor:
    def __init__(self, indicator_cols=None, metadata=None):
        self.indicator_cols=indicator_cols or INDICATOR_COLUMNS; self.metadata=metadata or INDICATOR_METADATA
    def _risk_transform(self, df):
        out=df.copy()
        for c in self.indicator_cols:
            d=self.metadata[c]['direction']
            if d=='inverse': out[c]=1-out[c]
            elif d=='bidirectional': out[c]=out[c].abs()
        return out
    def fit(self, df):
        x=self._risk_transform(df[self.indicator_cols]).astype(float)
        self.medians_=x.median(); x=x.fillna(self.medians_)
        self.lower_=x.quantile(.01); self.upper_=x.quantile(.99)
        xc=x.clip(self.lower_, self.upper_, axis=1)
        self.min_=xc.min(); self.max_=xc.max(); return self
    def transform(self, df):
        x=self._risk_transform(df[self.indicator_cols]).astype(float).fillna(self.medians_).clip(self.lower_, self.upper_, axis=1)
        return ((x-self.min_)/(self.max_-self.min_).replace(0,1)).to_numpy(float)
    def fit_transform(self, df): return self.fit(df).transform(df)
