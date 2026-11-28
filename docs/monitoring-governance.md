# Monitoring and model governance

## Feature drift
The pipeline calculates Population Stability Index (PSI) between training and test distributions for selected numeric features. PSI is a screening statistic; binning, sample size and reference-window selection affect interpretation.

## Subgroup screening
Test metrics are summarised by channel, region and merchant category. These are descriptive diagnostics, not fairness certification or legal compliance analysis.

## Operational monitoring required for real systems
- Input schema, completeness and range checks.
- Feature and score distribution monitoring.
- Calibration and outcome performance as delayed labels mature.
- Alert volume, investigator workload and queue ageing.
- False-positive and false-negative review outcomes.
- Subgroup impact and customer complaint monitoring.
- Model, data and threshold versioning.
- Incident response, rollback and change approval.

No automated adverse action should be taken solely from this demonstration.
