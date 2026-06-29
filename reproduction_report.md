# Reproduction Report

模型与实验流程复现完成，论文数值结果尚不能验证。

## Implemented formulas

- Temporal weights: `theta_i = exp(-alpha * delta_t_i)`.
- Weighted mean and covariance are fitted on training data only.
- PCA dimensionality is strict-configurable or selected by cumulative explained variance threshold.
- Entropy weights are combined with squared PCA loadings to produce component weights `gamma_k`.
- TDA attention subtracts positive `beta * delta_t` from raw attention scores and does not decay values.

## Data scale and split

Original paper data was not present in the repository. Expected full data is 10 projects, 12 subsystems each, and 72 monthly records from 2020-01 to 2025-12, for up to 8640 rows.

## Paper ambiguity and conflicts

The paper reports conflicting LSTM-TDA values:

- Table 5.3 all 20 indicators: RMSE=0.0462, MAE=0.0361, MAPE=9.5.
- Later text and tables 5.4 to 5.9: RMSE=0.0564, MAE=0.0441, MAPE=11.6.

The implementation records both targets for comparison only; they are not used for training or hard-coded outputs.

## Conclusion

Because the original monthly subsystem risk data is unavailable, numerical reproduction cannot be validated. Synthetic outputs, if generated, are pipeline demonstrations only and must be labelled `synthetic_demo`.
