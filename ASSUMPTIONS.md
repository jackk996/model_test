# Engineering Assumptions

- Synthetic data is only for tests and pipeline demonstrations and is labelled `synthetic_demo`.
- `alpha` for temporal PCA is configurable because the paper does not provide a value.
- Dropout is placed between LSTM outputs and attention for LSTM-TDA.
- LSTM-SA uses single-head scaled dot-product self-attention followed by mean pooling over time.
- `safe_mape` is the default MAPE definition with configurable epsilon.
- `workload_saturation_deviation` uses an absolute-deviation risk transform by default so negative deviations are not treated as risk-free.
