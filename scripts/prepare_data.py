#!/usr/bin/env python
import argparse, pathlib, sys
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from src.data.synthetic_generator import generate_synthetic_data
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); p.add_argument('--out',default='data/raw/synthetic_demo.csv'); a=p.parse_args()
 if a.synthetic:
  df=generate_synthetic_data(); pathlib.Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False); print(a.out)
 else: raise SystemExit('Provide paper data at data/raw/project_risk_monthly.csv or use --synthetic for synthetic_demo only.')
