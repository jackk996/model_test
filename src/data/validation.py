import pandas as pd
from dataclasses import dataclass, asdict
from .schema import INDICATOR_COLUMNS, KEY_COLUMNS, TARGET_COLUMN
@dataclass
class ValidationReport:
    missing_columns:list; missing_rate:dict; duplicate_records:int; time_gaps:list; range_violations:dict; entity_month_counts:dict; row_count:int
    def to_dict(self): return asdict(self)
def normalize_month(s): return pd.to_datetime(s).dt.to_period('M')
def validate_dataframe(df):
    req=KEY_COLUMNS+[TARGET_COLUMN]+INDICATOR_COLUMNS; missing=[c for c in req if c not in df.columns]
    work=df.copy(); gaps=[]; counts={}; dup=0; ranges={}
    if not missing:
        work['month']=normalize_month(work['month']); dup=int(work.duplicated(KEY_COLUMNS).sum())
        ranges[TARGET_COLUMN]=int(((work[TARGET_COLUMN]<0)|(work[TARGET_COLUMN]>1)).sum())
        for (p,s),g in work.sort_values('month').groupby(['project_id','subsystem_id']):
            months=list(g['month']); counts[f'{p}/{s}']=len(months)
            if len(months)>1:
                full=pd.period_range(months[0], months[-1], freq='M')
                miss=sorted(set(full)-set(months))
                if miss: gaps.append({'project_id':p,'subsystem_id':s,'missing_months':[str(x) for x in miss]})
    return ValidationReport(missing, df.isna().mean().to_dict(), dup, gaps, ranges, counts, len(df))
