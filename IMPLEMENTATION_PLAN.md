# Implementation Plan

## File structure

- `configs/strict_paper.yaml`, `configs/corrected.yaml`: experiment settings.
- `data/raw`, `data/interim`, `data/processed`: input/output data locations.
- `outputs/{checkpoints,metrics,tables,figures,predictions,explanations}`: experiment artifacts.
- `src/data`: schema, validation, preprocessing, sequence construction, synthetic data.
- `src/features`: entropy weighting and temporal weighted PCA.
- `src/models`: TDA layer, LSTM-TDA and baselines.
- `src/training`: seeding, training, grid search.
- `src/evaluation`: metrics, experiment runners, paper targets.
- `src/explainability`: risk tracing and dynamic control rules.
- `src/utils`: config and logging utilities.
- `scripts`: command line entry points.
- `tests`: unit tests.

## Module interfaces

- `validate_dataframe(df) -> ValidationReport` checks keys, ranges, missingness, duplicates, gaps, and entity month counts.
- `Preprocessor.fit/transform` fits only on train records and stores imputation, clipping, scaling, and transformations.
- `TemporalWeightedPCA.fit(X, timestamps)` and `transform(X)` expose sklearn-like behavior and persistence.
- `build_sequences(df, feature_cols, window_size)` returns `X_seq`, `y`, and metadata without crossing entities or time gaps.
- `TemporalDecayAttention` returns context, attention weights, and positive beta.
- `build_model(name, config)` creates BP, LSTM, LSTM-AM, LSTM-SA, or LSTM-TDA models.
- `train_and_evaluate(...)` trains with a seed and saves metrics/predictions/artifacts.
- `explain_prediction(sample_id, ...)` returns JSON and Markdown risk trace output.

## Data flow

1. Read raw CSV from `data/raw/project_risk_monthly.csv` or generate synthetic demo data when explicitly requested.
2. Validate schema and produce an audit report.
3. Assign split by target month.
4. Fit preprocessing and PCA on training records only.
5. Transform all splits with frozen train-fitted objects.
6. Build subsystem-independent windows whose target month determines split.
7. Train models and baselines.
8. Save metrics, predictions, plots, PCA artifacts, model weights, run metadata, and reports.

## Ambiguities to confirm

- Original paper data source and exact raw indicator units are unavailable.
- Paper does not specify PCA temporal decay `alpha`; it is configurable and searched/analyzed.
- Dropout placement is not explicit; default is between LSTM output and attention.
- LSTM-SA aggregation is not explicit; default is time-average pooling.
- MAPE convention is not explicit; default is `safe_mape`.
- Paper reports conflicting LSTM-TDA values (`0.0462/0.0361/9.5` vs `0.0564/0.0441/11.6`).

## Acceptance criteria

- Repository audit and data requirements are documented before implementation.
- Missing paper data never results in claims of numerical reproduction.
- All training-fitted transformations are learned from train data only.
- Time-based splitting and entity-safe windows prevent leakage.
- TDA layer passes shape, normalization, positivity, monotonic-decay, and gradient tests.
- Risk levels/actions and risk trace reports are deterministic and structured.
- Experiment outputs preserve all seeds and distinguish `synthetic_demo` from real-data reproduction.
