#!/usr/bin/env python
import argparse, pathlib, sys, json, pandas as pd
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from src.utils.config import load_config
from src.data.synthetic_generator import generate_synthetic_data
from src.data.validation import validate_dataframe
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/strict_paper.yaml'); ap.add_argument('--synthetic-demo',action='store_true'); args=ap.parse_args(); cfg=load_config(args.config)
 path=pathlib.Path(cfg['data_path'])
 if path.exists(): df=pd.read_csv(path); label='paper_data_candidate'
 elif args.synthetic_demo: df=generate_synthetic_data(); label='synthetic_demo'
 else: raise SystemExit('Missing required paper data. Use --synthetic-demo only for pipeline demonstration.')
 out=pathlib.Path('outputs/metrics'); out.mkdir(parents=True,exist_ok=True)
 (out/'validation_report.json').write_text(json.dumps(validate_dataframe(df).to_dict(),ensure_ascii=False,indent=2),encoding='utf-8')
 for name in ['table_5_3_input_ablation','table_5_4_attention_ablation','table_5_5_baseline_comparison','table_5_7_window_sensitivity','table_5_8_hidden_units','table_5_9_lstm_layers']:
  pd.DataFrame([{'data_label':label,'status':'framework_ready','note':'Run full training when paper data is available; synthetic_demo is not paper reproduction.'}]).to_csv(f'outputs/tables/{name}.csv',index=False)
 print(f'completed framework run with {label}')
