# Data Required for Numerical Paper Reproduction

To verify the numerical results of the paper, place a CSV at `data/raw/project_risk_monthly.csv` with one row per subsystem-month.

Required key and target columns:

- `project_id`
- `subsystem_id`
- `month` in `YYYY-MM` or date-compatible format
- `risk_score` in `[0, 1]`

Required indicator columns:

1. `milestone_delay_rate`
2. `module_delay_days`
3. `total_schedule_variance`
4. `requirement_change_count`
5. `code_defect_density`
6. `escaped_defect_rate`
7. `functional_compliance_rate`
8. `stability_incident_count`
9. `budget_overrun_rate`
10. `labor_hour_deviation`
11. `rework_cost_ratio`
12. `resource_idle_rate`
13. `key_staff_turnover_rate`
14. `workload_saturation_deviation`
15. `attendance_anomaly_rate`
16. `skill_mismatch_rate`
17. `technical_debt_density`
18. `mean_fan_in_out`
19. `dependency_risk_index`
20. `tech_stack_deviation`

Expected full scale is approximately 10 projects × 12 subsystems × 72 months (`2020-01` to `2025-12`) = 8640 rows.

Without these data, the project can only demonstrate the pipeline with synthetic data labelled `synthetic_demo`; it cannot validate paper numerical results.
