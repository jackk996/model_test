# Repository Audit

Audit date: 2026-06-29

## Findings

The repository was empty at audit time. No existing source files, data files, notebooks, models, configuration files, checkpoints, metrics, tables, figures, predictions, or experiment outputs were present.

## Required paper data not found

The following required inputs were not found:

- Raw or processed project risk data.
- The 20 required risk indicator columns.
- Entity/time keys: `project_id`, `subsystem_id`, `month`.
- Monthly ground-truth risk score: `risk_score`.
- Existing models, scripts, notebooks, configs, or prior experiment results.

## Consequence

The implementation can provide a reproducible and auditable modeling/experiment framework, but paper numerical results cannot be verified without the original data. Synthetic data, when used, is marked as `synthetic_demo` and must not be described as a paper-result reproduction.
