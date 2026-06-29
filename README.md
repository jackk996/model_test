# Software Project Risk Early Warning Framework

This repository implements an auditable Python/TensorFlow framework for temporal weighted PCA, LSTM-TDA risk prediction, baselines, sensitivity analysis, risk tracing, and four-level dynamic control.

## Data status

The repository audit found no original paper data. Therefore, the framework can be run, tested, and demonstrated, but paper numerical results cannot be verified until the required CSV is provided. Synthetic data is labelled `synthetic_demo` and is not a paper-result reproduction.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place paper data at:

```text
data/raw/project_risk_monthly.csv
```

See `DATA_REQUIRED.md` for required columns and scale. To create demo-only synthetic data:

```bash
python scripts/prepare_data.py --synthetic --out data/raw/synthetic_demo.csv
```

## Run

```bash
python scripts/run_all_experiments.py --config configs/strict_paper.yaml
```

For demo-only execution without paper data:

```bash
python scripts/run_all_experiments.py --config configs/strict_paper.yaml --synthetic-demo
```

## Test

```bash
pytest
```
